"""Bounded ReAct Agent Orchestrator with JSON Self-Correction & Telemetry."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from agentlens.config import PROVIDER_PRICING
from agentlens.context_engine import ContextEngine, estimate_tokens
from agentlens.prompts import build_agent_messages, build_json_repair_message, get_prompt_template
from agentlens.providers import BaseLLMProvider, get_provider
from agentlens.schemas import AgentRequest, AgentResponse, Citation, ToolStep
from agentlens.tools import ToolRegistry


def _parse_json_output(raw: str) -> Tuple[Optional[Dict[str, Any]], str]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            return None, "Expected a JSON object."
        return parsed, ""
    except json.JSONDecodeError as exc:
        return None, str(exc)


class AgentOrchestrator:
    """Runs bounded Thought -> Action -> Observation -> Final Answer loops."""

    def __init__(self, context_engine: ContextEngine, tool_registry: ToolRegistry) -> None:
        self.context_engine = context_engine
        self.tool_registry = tool_registry

    def run(self, req: AgentRequest, provider: Optional[BaseLLMProvider] = None) -> AgentResponse:
        started = time.perf_counter()
        llm = provider or get_provider(req.provider)
        template = get_prompt_template(req.prompt_version)

        context_text, history_text, ctx_report = self.context_engine.build_context_window(
            query=req.query,
            system_prompt=template.system_prompt,
            history=req.history,
            token_budget=req.token_budget,
            top_k=req.top_k,
        )

        # Track real retrieved chunk metadata for grounded citation verification
        known_chunks: Dict[str, Dict[str, str]] = {
            c.chunk_id: {"doc_id": c.doc_id, "heading": c.heading, "snippet": c.text[:160].replace("\n", " ")}
            for c in ctx_report.selected_chunks
        }

        tool_schemas = self.tool_registry.list_schemas()
        observations: List[Dict[str, Any]] = []
        steps: List[ToolStep] = []
        tools_used: List[str] = []

        total_in_tokens = 0
        total_out_tokens = 0
        json_repaired = False
        format_valid = True
        final_answer = ""
        cited_ids: List[str] = []
        refused = False

        for step_num in range(1, req.max_steps + 1):
            messages = build_agent_messages(
                template=template,
                query=req.query,
                context_text=context_text,
                history_text=history_text,
                tool_schemas=tool_schemas,
                observations=observations,
            )
            total_in_tokens += sum(estimate_tokens(m["content"]) for m in messages)

            raw = llm.generate(
                messages=messages,
                prompt_version=template.version,
                raw_query=req.query,
                observations=observations,
                context_text=context_text,
            )
            total_out_tokens += estimate_tokens(raw)

            parsed, err = _parse_json_output(raw)
            if parsed is None:
                # 1 automatic JSON repair retry
                json_repaired = True
                repair_messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": build_json_repair_message(raw, err)},
                ]
                repaired_raw = llm.generate(
                    messages=repair_messages,
                    prompt_version=template.version,
                    raw_query=req.query,
                    observations=observations,
                    context_text=context_text,
                )
                total_out_tokens += estimate_tokens(repaired_raw)
                parsed, err2 = _parse_json_output(repaired_raw)
                if parsed is None:
                    format_valid = False
                    final_answer = raw.strip()
                    break

            thought = str(parsed.get("thought", "")).strip()
            action = str(parsed.get("action", "final")).strip()
            tool_args = parsed.get("tool_args") if isinstance(parsed.get("tool_args"), dict) else {}

            if action == "final" or not action:
                final_answer = str(parsed.get("final_answer", "")).strip()
                cited_ids = [str(c) for c in (parsed.get("citations") or [])]
                refused = bool(parsed.get("refused", False))
                break

            t_start = time.perf_counter()
            obs = self.tool_registry.execute(action, tool_args)
            t_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

            if action == "search_knowledge_base" and obs.get("ok"):
                for r in obs.get("results", []):
                    known_chunks[r["chunk_id"]] = {
                        "doc_id": r["doc_id"],
                        "heading": r["heading"],
                        "snippet": r["text"][:160].replace("\n", " "),
                    }

            tools_used.append(action)
            observations.append({"tool_name": action, "data": obs})
            steps.append(
                ToolStep(
                    step=step_num,
                    thought=thought,
                    tool_name=action,
                    tool_args=tool_args,
                    observation=obs,
                    ok=bool(obs.get("ok", True)),
                    latency_ms=t_ms,
                )
            )
        else:
            if not final_answer:
                final_answer = "Reached maximum reasoning steps without finalizing an answer."

        # Verify citations against actually retrieved chunk IDs
        verified_citations: List[Citation] = []
        for cid in cited_ids:
            if cid in known_chunks:
                meta = known_chunks[cid]
                verified_citations.append(
                    Citation(
                        chunk_id=cid,
                        doc_id=meta["doc_id"],
                        heading=meta["heading"],
                        snippet=meta["snippet"],
                    )
                )

        pricing = PROVIDER_PRICING.get(llm.name, {"input": 0.0, "output": 0.0})
        cost_usd = round(
            (total_in_tokens / 1000.0) * pricing["input"]
            + (total_out_tokens / 1000.0) * pricing["output"],
            6,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return AgentResponse(
            query=req.query,
            answer=final_answer,
            refused=refused,
            prompt_version=template.version,
            provider=llm.name,
            model=llm.model,
            is_live_llm=llm.is_live_llm,
            citations=verified_citations,
            steps=steps,
            tools_used=tools_used,
            context_report=ctx_report,
            input_tokens=total_in_tokens,
            output_tokens=total_out_tokens,
            estimated_cost_usd=cost_usd,
            latency_ms=latency_ms,
            json_repaired=json_repaired,
            format_valid=format_valid,
        )
