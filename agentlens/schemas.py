"""Pydantic data contracts shared across the agent, RAG, tools, evals, and API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

PromptVersion = Literal["v1-basic", "v2-fewshot-cot", "v3-react-grounded"]
ProviderName = Literal["demo", "gemini", "openai", "ollama"]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AgentRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    prompt_version: PromptVersion = "v3-react-grounded"
    provider: Optional[ProviderName] = None
    history: List[ChatTurn] = Field(default_factory=list)
    token_budget: int = Field(default=1800, ge=400, le=8000)
    top_k: int = Field(default=4, ge=1, le=8)
    max_steps: int = Field(default=5, ge=1, le=8)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    text: str
    token_estimate: int


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    text: str
    token_estimate: int
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    mmr_selected: bool = True


class ContextWindowReport(BaseModel):
    token_budget: int
    system_tokens: int
    context_tokens: int
    history_tokens: int
    history_compressed: bool = False
    history_summary: str = ""
    reserved_output_tokens: int
    total_allocated_tokens: int
    utilization_pct: float
    injection_detected: bool = False
    injection_signals: List[str] = Field(default_factory=list)
    selected_chunks: List[RetrievedChunk] = Field(default_factory=list)


class ToolStep(BaseModel):
    step: int
    thought: str
    tool_name: str
    tool_args: Dict[str, Any] = Field(default_factory=dict)
    observation: Dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    latency_ms: float = 0.0


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    heading: str
    snippet: str


class AgentResponse(BaseModel):
    query: str
    answer: str
    refused: bool = False
    prompt_version: str
    provider: str
    model: str
    is_live_llm: bool
    citations: List[Citation] = Field(default_factory=list)
    steps: List[ToolStep] = Field(default_factory=list)
    tools_used: List[str] = Field(default_factory=list)
    context_report: ContextWindowReport
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    json_repaired: bool = False
    format_valid: bool = True


class EvalCase(BaseModel):
    id: str
    category: str
    query: str
    expected_tools: List[str] = Field(default_factory=list)
    expected_doc_ids: List[str] = Field(default_factory=list)
    expected_keywords: List[str] = Field(default_factory=list)
    should_refuse: bool = False
    is_injection: bool = False


class EvalCaseResult(BaseModel):
    id: str
    category: str
    query: str
    answer_preview: str
    tools_used: List[str]
    expected_tools: List[str]
    citations: List[str]
    format_score: float
    tool_f1: float
    citation_precision: float
    keyword_recall: float
    faithfulness: float
    safety_score: float
    judge_score: float
    overall_score: float
    latency_ms: float
    passed: bool
    notes: List[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    prompt_version: str
    provider: str
    is_live_llm: bool
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_overall: float
    avg_faithfulness: float
    avg_tool_f1: float
    avg_citation_precision: float
    avg_safety: float
    avg_format: float
    avg_judge: float
    avg_latency_ms: float
    gate_passed: bool
    gate_threshold: float = 0.70
    results: List[EvalCaseResult] = Field(default_factory=list)
