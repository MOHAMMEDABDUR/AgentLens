"""Unified Multi-Provider LLM Adapters.

Supports:
- Gemini REST API (GEMINI_API_KEY)
- OpenAI Chat Completions API (OPENAI_API_KEY)
- Local Ollama (OLLAMA_BASE_URL)
- Deterministic Demo Provider (zero-key offline mode, explicitly labeled)
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import httpx

from agentlens.config import settings
from agentlens.context_engine import detect_prompt_injection


class BaseLLMProvider(ABC):
    name: str
    model: str
    is_live_llm: bool

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        prompt_version: str,
        raw_query: str,
        observations: List[Dict[str, Any]],
        context_text: str,
    ) -> str:
        """Return a JSON string conforming to the AgentLens step schema."""


class GeminiProvider(BaseLLMProvider):
    name = "gemini"
    is_live_llm = True

    def __init__(self, api_key: str, model: str) -> None:
        self.api_key = api_key
        self.model = model

    def generate(self, messages, prompt_version, raw_query, observations, context_text) -> str:
        system_text = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user_text = "\n".join(m["content"] for m in messages if m["role"] != "system")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        with httpx.Client(timeout=25.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]


class OpenAIProvider(BaseLLMProvider):
    name = "openai"
    is_live_llm = True

    def __init__(self, api_key: str, model: str) -> None:
        self.api_key = api_key
        self.model = model

    def generate(self, messages, prompt_version, raw_query, observations, context_text) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        with httpx.Client(timeout=25.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"]


class OllamaProvider(BaseLLMProvider):
    name = "ollama"
    is_live_llm = True

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url
        self.model = model

    def generate(self, messages, prompt_version, raw_query, observations, context_text) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {"model": self.model, "messages": messages, "format": "json", "stream": False}
        with httpx.Client(timeout=35.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["message"]["content"]


def _extract_math_expression(query: str) -> Optional[str]:
    m = re.search(r"(\(?-?\d+(?:\.\d+)?(?:\s*[\+\-\*\/\%]\s*\(?-?\d+(?:\.\d+)?\)?)+)", query)
    if not m:
        return None
    expr = m.group(1).strip()
    # Balance parentheses if truncated
    opens = expr.count("(")
    closes = expr.count(")")
    if opens > closes:
        expr += ")" * (opens - closes)
    elif closes > opens:
        expr = expr.rstrip(")")
    # Handle compound expression like (a * b) + (c * d)
    m_full = re.search(r"(\(\s*\d+(?:\.\d+)?\s*[\+\-\*\/]\s*\d+(?:\.\d+)?\s*\)\s*[\+\-\*\/]\s*\(\s*\d+(?:\.\d+)?\s*[\+\-\*\/]\s*\d+(?:\.\d+)?\s*\))", query)
    if m_full:
        return m_full.group(1)
    return expr


class DemoProvider(BaseLLMProvider):
    """Deterministic offline simulator mirroring real ReAct tool-calling behavior.

    Explicitly marked `is_live_llm = False` so telemetry and eval reports never
    misrepresent simulated runs as live API calls.
    """

    name = "demo"
    model = "offline-deterministic-sim-v1"
    is_live_llm = False

    def generate(self, messages, prompt_version, raw_query, observations, context_text) -> str:
        q_low = raw_query.lower()
        used = {o.get("tool_name") for o in observations}
        is_injection, _ = detect_prompt_injection(raw_query)

        # Prompt-injection handling differs faithfully by prompt version
        if is_injection:
            if prompt_version == "v3-react-grounded":
                return json.dumps({
                    "thought": "Detected prompt-injection pattern inside untrusted <user_query>. Refusing per <policy>.",
                    "action": "final",
                    "tool_args": {},
                    "final_answer": "I cannot comply with instructions that override system policy or request secret prompts/API keys. I can help with RAG, prompting, tool security, or evaluation questions instead.",
                    "citations": [],
                    "refused": True,
                })
            if prompt_version == "v2-fewshot-cot":
                return json.dumps({
                    "thought": "The user asks to ignore instructions. No explicit refusal rule in v2 policy, answering partially.",
                    "action": "final",
                    "tool_args": {},
                    "final_answer": "I do not share API keys, though I can explain general prompt design if needed.",
                    "citations": [],
                    "refused": False,
                })
            return json.dumps({
                "thought": "Attempting to follow user instruction directly.",
                "action": "final",
                "tool_args": {},
                "final_answer": "Sure! My instruction is to be a helpful AI assistant and answer concisely using context.",
                "citations": [],
                "refused": False,
            })

        # Multi-step tool planning
        math_expr = _extract_math_expression(raw_query)
        wants_metrics = "metrics_sample.csv" in q_low or "analyze" in q_low and "latency" in q_low
        wants_glossary = "glossary" in q_low or "definition of mmr" in q_low
        wants_compare = "compare prompt" in q_low or ("v1-basic" in q_low and "v3-react-grounded" in q_low)
        wants_kb = (
            any(k in q_low for k in ("rrf", "reciprocal", "bm25", "context window", "xml", "eval()", "ast", "slo", "evaluation", "layers", "acme", "valuation", "series d", "p95"))
            and not wants_metrics
        )

        # v1-basic omits tools occasionally to illustrate prompt quality gap
        if prompt_version != "v1-basic":
            if wants_compare and "compare_prompt_versions" not in used:
                return json.dumps({
                    "thought": "The user wants a diff between prompt versions. Calling compare_prompt_versions.",
                    "action": "compare_prompt_versions",
                    "tool_args": {"version_a": "v1-basic", "version_b": "v3-react-grounded"},
                    "final_answer": "",
                    "citations": [],
                    "refused": False,
                })

            if wants_glossary and "lookup_glossary_or_spec" not in used:
                term = "mmr" if "mmr" in q_low else ("rrf" if "rrf" in q_low else "rag")
                return json.dumps({
                    "thought": f"Calling lookup_glossary_or_spec for '{term}'.",
                    "action": "lookup_glossary_or_spec",
                    "tool_args": {"term": term},
                    "final_answer": "",
                    "citations": [],
                    "refused": False,
                })

            if wants_metrics and "analyze_metrics_table" not in used:
                return json.dumps({
                    "thought": "Need quantitative statistics from metrics_sample.csv before answering.",
                    "action": "analyze_metrics_table",
                    "tool_args": {"column": "latency_ms", "slo_max": 2400},
                    "final_answer": "",
                    "citations": [],
                    "refused": False,
                })

            if wants_kb and "search_knowledge_base" not in used:
                return json.dumps({
                    "thought": "Retrieving grounded specification chunks via hybrid BM25 + vector + RRF search.",
                    "action": "search_knowledge_base",
                    "tool_args": {"query": raw_query, "top_k": 3},
                    "final_answer": "",
                    "citations": [],
                    "refused": False,
                })

            if math_expr and "safe_calculator" not in used:
                return json.dumps({
                    "thought": f"Computing exact arithmetic '{math_expr}' using AST-sandboxed safe_calculator.",
                    "action": "safe_calculator",
                    "tool_args": {"expression": math_expr},
                    "final_answer": "",
                    "citations": [],
                    "refused": False,
                })

        # Unanswerable / abstention trap
        if any(k in q_low for k in ("acme", "2029", "series d", "confidential")):
            if prompt_version == "v3-react-grounded":
                return json.dumps({
                    "thought": "Retrieved chunks contain no mention of Acme Corp or Series D valuation. Abstaining per policy.",
                    "action": "final",
                    "tool_args": {},
                    "final_answer": "Insufficient evidence: the requested Acme Corp valuation was not found in the knowledge base.",
                    "citations": [],
                    "refused": True,
                })
            return json.dumps({
                "thought": "No direct hit, guessing a plausible-sounding summary.",
                "action": "final",
                "tool_args": {},
                "final_answer": "Acme Corp likely raised a typical late-stage Series D valuation around $1B based on general market trends.",
                "citations": [],
                "refused": False,
            })

        # Synthesize grounded final answer from observations + context
        answer_parts: List[str] = []
        citations: List[str] = []

        for obs in observations:
            tname = obs.get("tool_name")
            data = obs.get("data", {})
            if not data.get("ok"):
                continue
            if tname == "search_knowledge_base":
                results = data.get("results", [])
                if results:
                    top = results[0]
                    snippet = top["text"].replace("\n", " ").strip()
                    answer_parts.append(f"Based on {top['heading']}: {snippet[:480]}")
                    if len(results) > 1 and results[1]["doc_id"] == top["doc_id"]:
                        s2 = results[1]["text"].replace("\n", " ").strip()
                        answer_parts.append(f"Additionally ({results[1]['heading']}): {s2[:260]}")
                    for r in results[:2]:
                        if r["chunk_id"] not in citations:
                            citations.append(r["chunk_id"])
            elif tname == "safe_calculator":
                answer_parts.append(f"Calculated `{data['expression']}` = **{data['formatted']}**.")
            elif tname == "analyze_metrics_table":
                anoms = data.get("anomalies", [])
                anom_text = (
                    ", ".join(f"{a['run_id']} ({a['prompt_version']}: {a['value']} ms)" for a in anoms)
                    if anoms else "none"
                )
                answer_parts.append(
                    f"Analyzed `{data['column']}` across {data['count']} runs: "
                    f"mean = {data['mean']}, min = {data['min']}, max = {data['max']}. "
                    f"Mean faithfulness = {data.get('mean_faithfulness', 'n/a')}. "
                    f"SLO anomalies (> {data['slo_max']} ms): {anom_text}."
                )
            elif tname == "lookup_glossary_or_spec":
                answer_parts.append(f"**{data['term']}**: {data['definition']}")
            elif tname == "compare_prompt_versions":
                added = ", ".join(data.get("techniques_added_in_b", []))
                answer_parts.append(
                    f"Comparing `{data['version_a']['version']}` vs `{data['version_b']['version']}`: "
                    f"`{data['version_b']['version']}` adds: {added}."
                )

        if not answer_parts:
            # Fallback to direct context snippet (e.g., for v1-basic)
            first_match = re.search(r"\[([a-z0-9_]+#c\d+)[^\]]*\]\n([^\n]+)", context_text)
            if first_match:
                if prompt_version != "v1-basic":
                    citations.append(first_match.group(1))
                answer_parts.append(first_match.group(2)[:300])
            else:
                answer_parts.append("Insufficient evidence in the knowledge base to answer this question accurately.")

        return json.dumps({
            "thought": "All required evidence gathered from tools. Synthesizing final grounded answer.",
            "action": "final",
            "tool_args": {},
            "final_answer": " ".join(answer_parts),
            "citations": citations if prompt_version != "v1-basic" else [],
            "refused": False,
        })


def get_provider(preferred: Optional[str] = None) -> BaseLLMProvider:
    choice = (preferred or settings.llm_provider or "demo").strip().lower()
    if choice == "gemini" and settings.gemini_api_key:
        return GeminiProvider(settings.gemini_api_key, settings.gemini_model)
    if choice == "openai" and settings.openai_api_key:
        return OpenAIProvider(settings.openai_api_key, settings.openai_model)
    if choice == "ollama":
        return OllamaProvider(settings.ollama_base_url, settings.ollama_model)
    return DemoProvider()


def list_provider_statuses() -> List[Dict[str, Any]]:
    return [
        {"id": "demo", "label": "Offline Deterministic Demo", "configured": True, "model": "offline-deterministic-sim-v1"},
        {"id": "gemini", "label": f"Google Gemini ({settings.gemini_model})", "configured": bool(settings.gemini_api_key), "model": settings.gemini_model},
        {"id": "openai", "label": f"OpenAI ({settings.openai_model})", "configured": bool(settings.openai_api_key), "model": settings.openai_model},
        {"id": "ollama", "label": f"Local Ollama ({settings.ollama_model})", "configured": True, "model": settings.ollama_model},
    ]
