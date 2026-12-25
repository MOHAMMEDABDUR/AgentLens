"""Typed Tool Registry with Safe Sandboxed Execution.

Every tool exposes a JSON Schema contract and returns structured dicts so the
ReAct agent can inspect observations and recover cleanly from bad arguments.
"""

from __future__ import annotations

import ast
import csv
import math
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List

from agentlens.context_engine import ContextEngine
from agentlens.prompts import PROMPT_REGISTRY

SAFE_OPS: Dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

GLOSSARY: Dict[str, str] = {
    "mmr": "Maximal Marginal Relevance — diversity-aware reranking that balances query relevance against inter-chunk redundancy.",
    "rrf": "Reciprocal Rank Fusion — rank-aggregation formula sum(1 / (k + rank_i)) combining BM25 lexical and vector retrieval.",
    "react": "Reasoning and Acting — agent prompting loop alternating Thought, Action (tool call), and Observation.",
    "cot": "Chain-of-Thought — prompting technique instructing the model to reason step by step before answering.",
    "faithfulness": "Groundedness metric measuring whether claims in an LLM answer are supported by retrieved context.",
    "rag": "Retrieval-Augmented Generation — grounding LLM responses in dynamically retrieved external documents.",
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large for safe evaluation.")
        return float(SAFE_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPS:
        return float(SAFE_OPS[type(node.op)](_eval_ast_node(node.operand)))
    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


def safe_calculate(expression: str) -> Dict[str, Any]:
    """Safely evaluate arithmetic expressions using Python AST (never eval())."""
    cleaned = (expression or "").strip()
    if not cleaned:
        return {"ok": False, "error": "Empty expression."}
    if len(cleaned) > 120:
        return {"ok": False, "error": "Expression exceeds max safe length."}
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_ast_node(tree.body)
        if math.isnan(value) or math.isinf(value):
            return {"ok": False, "error": "Expression evaluated to non-finite number."}
        rounded = round(value, 6)
        display = str(int(rounded)) if rounded == int(rounded) else f"{rounded:g}"
        return {"ok": True, "expression": cleaned, "result": rounded, "formatted": display}
    except ZeroDivisionError:
        return {"ok": False, "error": "Division by zero."}
    except Exception as exc:
        return {"ok": False, "error": f"Invalid math expression: {exc}"}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[[Dict[str, Any]], Dict[str, Any]]

    def to_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """Central registry for LLM function-calling tools."""

    def __init__(self, context_engine: ContextEngine, metrics_csv: Path) -> None:
        self.context_engine = context_engine
        self.metrics_csv = Path(metrics_csv)
        self._tools: Dict[str, ToolSpec] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            ToolSpec(
                name="search_knowledge_base",
                description="Hybrid BM25 + TF-IDF cosine + RRF search over the local LLM engineering knowledge base.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "top_k": {"type": "integer", "default": 4, "minimum": 1, "maximum": 6},
                    },
                    "required": ["query"],
                },
                handler=self._tool_search_kb,
            )
        )
        self.register(
            ToolSpec(
                name="safe_calculator",
                description="AST-sandboxed arithmetic calculator for cost, token, and latency math (no eval).",
                parameters={
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "Arithmetic expression, e.g. (1250*0.00015)+(340*0.0006)"},
                    },
                    "required": ["expression"],
                },
                handler=lambda args: safe_calculate(str(args.get("expression", ""))),
            )
        )
        self.register(
            ToolSpec(
                name="analyze_metrics_table",
                description="Compute mean, min, max, and anomaly flags (above SLO threshold) on metrics_sample.csv.",
                parameters={
                    "type": "object",
                    "properties": {
                        "column": {"type": "string", "default": "latency_ms"},
                        "slo_max": {"type": "number", "default": 2400},
                    },
                },
                handler=self._tool_analyze_metrics,
            )
        )
        self.register(
            ToolSpec(
                name="lookup_glossary_or_spec",
                description="Look up concise definitions for AI/LLM engineering terms (MMR, RRF, ReAct, CoT, RAG, faithfulness).",
                parameters={
                    "type": "object",
                    "properties": {
                        "term": {"type": "string", "description": "Acronym or term to define"},
                    },
                    "required": ["term"],
                },
                handler=self._tool_lookup_glossary,
            )
        )
        self.register(
            ToolSpec(
                name="compare_prompt_versions",
                description="Compare techniques and guardrails between two registered prompt template versions.",
                parameters={
                    "type": "object",
                    "properties": {
                        "version_a": {"type": "string", "default": "v1-basic"},
                        "version_b": {"type": "string", "default": "v3-react-grounded"},
                    },
                },
                handler=self._tool_compare_prompts,
            )
        )

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_schemas(self) -> List[Dict[str, Any]]:
        return [spec.to_schema() for spec in self._tools.values()]

    def execute(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        spec = self._tools.get(name)
        if not spec:
            return {"ok": False, "error": f"Unknown tool '{name}'. Available: {list(self._tools)}"}
        try:
            return spec.handler(args or {})
        except Exception as exc:
            return {"ok": False, "error": f"Tool execution error: {exc}"}

    def _tool_search_kb(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query", "")).strip()
        top_k = max(1, min(6, int(args.get("top_k", 4) or 4)))
        chunks = self.context_engine.retrieve(query, top_k=top_k, use_mmr=True)
        return {
            "ok": True,
            "count": len(chunks),
            "results": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "heading": c.heading,
                    "rrf_score": c.rrf_score,
                    "text": c.text,
                }
                for c in chunks
            ],
        }

    def _tool_analyze_metrics(self, args: Dict[str, Any]) -> Dict[str, Any]:
        column = str(args.get("column", "latency_ms")).strip()
        slo_max = float(args.get("slo_max", 2400))
        if not self.metrics_csv.exists():
            return {"ok": False, "error": "metrics_sample.csv not found."}

        values: List[float] = []
        anomalies: List[Dict[str, Any]] = []
        faithfulness_vals: List[float] = []
        with self.metrics_csv.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if column not in row:
                    return {"ok": False, "error": f"Column '{column}' not in dataset."}
                val = float(row[column])
                values.append(val)
                if "faithfulness" in row:
                    faithfulness_vals.append(float(row["faithfulness"]))
                if column == "latency_ms" and val > slo_max:
                    anomalies.append({"run_id": row.get("run_id"), "prompt_version": row.get("prompt_version"), "value": val})

        if not values:
            return {"ok": False, "error": "Dataset is empty."}

        result = {
            "ok": True,
            "column": column,
            "count": len(values),
            "mean": round(sum(values) / len(values), 2),
            "min": round(min(values), 2),
            "max": round(max(values), 2),
            "slo_max": slo_max,
            "anomalies": anomalies,
        }
        if faithfulness_vals:
            result["mean_faithfulness"] = round(sum(faithfulness_vals) / len(faithfulness_vals), 3)
        return result

    def _tool_lookup_glossary(self, args: Dict[str, Any]) -> Dict[str, Any]:
        term = str(args.get("term", "")).strip().lower()
        for key, definition in GLOSSARY.items():
            if key == term or key in term:
                return {"ok": True, "term": key.upper(), "definition": definition}
        return {"ok": False, "error": f"Term '{term}' not found. Available: {sorted(GLOSSARY.keys())}"}

    def _tool_compare_prompts(self, args: Dict[str, Any]) -> Dict[str, Any]:
        va = str(args.get("version_a", "v1-basic")).strip()
        vb = str(args.get("version_b", "v3-react-grounded")).strip()
        pa = PROMPT_REGISTRY.get(va)
        pb = PROMPT_REGISTRY.get(vb)
        if not pa or not pb:
            return {"ok": False, "error": f"Unknown version. Available: {list(PROMPT_REGISTRY.keys())}"}
        added = [t for t in pb.techniques if t not in pa.techniques]
        return {
            "ok": True,
            "version_a": {"version": pa.version, "techniques": pa.techniques},
            "version_b": {"version": pb.version, "techniques": pb.techniques},
            "techniques_added_in_b": added,
        }
