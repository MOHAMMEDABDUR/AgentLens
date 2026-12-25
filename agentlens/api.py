"""FastAPI Application & Workbench Server for AgentLens."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agentlens.agent import AgentOrchestrator
from agentlens.config import settings
from agentlens.context_engine import ContextEngine
from agentlens.evals import compare_prompt_versions, evaluate_version, load_eval_dataset
from agentlens.prompts import get_prompt_template, list_prompt_templates
from agentlens.providers import get_provider, list_provider_statuses
from agentlens.schemas import AgentRequest, AgentResponse, ChatTurn, ContextWindowReport, EvalReport
from agentlens.tools import ToolRegistry

app = FastAPI(
    title="AgentLens API",
    version="1.0.0",
    description="Agentic RAG, Tool-Calling, Context Engineering & LLM Evaluation Workbench",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

context_engine = ContextEngine(kb_dir=settings.kb_dir)
tool_registry = ToolRegistry(context_engine=context_engine, metrics_csv=settings.metrics_csv)
orchestrator = AgentOrchestrator(context_engine=context_engine, tool_registry=tool_registry)
eval_dataset = load_eval_dataset(settings.eval_dataset)


class ContextInspectRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    prompt_version: str = "v3-react-grounded"
    history: List[ChatTurn] = Field(default_factory=list)
    token_budget: int = Field(default=1800, ge=400, le=8000)
    top_k: int = Field(default=4, ge=1, le=8)


class EvalRunRequest(BaseModel):
    prompt_version: str = "v3-react-grounded"
    provider: Optional[str] = None
    gate_threshold: float = Field(default=0.70, ge=0.0, le=1.0)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "AgentLens",
        "provider_default": settings.llm_provider,
        "chunks_indexed": len(context_engine.chunks),
        "documents_indexed": len(context_engine.list_documents()),
        "eval_cases": len(eval_dataset),
    }


@app.get("/api/providers")
def get_providers():
    return {"default": settings.llm_provider, "providers": list_provider_statuses()}


@app.get("/api/prompts")
def get_prompts():
    return {"prompts": list_prompt_templates()}


@app.get("/api/tools")
def get_tools():
    return {"tools": tool_registry.list_schemas()}


@app.get("/api/documents")
def get_documents():
    return {"documents": context_engine.list_documents(), "total_chunks": len(context_engine.chunks)}


@app.post("/api/context/inspect", response_model=ContextWindowReport)
def inspect_context(req: ContextInspectRequest):
    tpl = get_prompt_template(req.prompt_version)
    _, _, report = context_engine.build_context_window(
        query=req.query,
        system_prompt=tpl.system_prompt,
        history=req.history,
        token_budget=req.token_budget,
        top_k=req.top_k,
    )
    return report


@app.post("/api/agent/run", response_model=AgentResponse)
def run_agent(req: AgentRequest):
    provider = get_provider(req.provider)
    try:
        return orchestrator.run(req, provider=provider)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent execution failed: {exc}") from exc


@app.post("/api/evals/run", response_model=EvalReport)
def run_evals(req: EvalRunRequest):
    provider = get_provider(req.provider)
    return evaluate_version(
        orchestrator=orchestrator,
        dataset=eval_dataset,
        prompt_version=req.prompt_version,
        provider=provider,
        gate_threshold=req.gate_threshold,
    )


@app.get("/api/evals/compare")
def compare_evals(provider: Optional[str] = Query(default=None)):
    llm = get_provider(provider)
    reports = compare_prompt_versions(orchestrator, eval_dataset, provider=llm)
    return {
        "provider": llm.name,
        "is_live_llm": llm.is_live_llm,
        "comparison": {k: v.model_dump() for k, v in reports.items()},
    }


@app.get("/")
def serve_root():
    return FileResponse(str(settings.web_dir / "index.html"))


@app.get("/{filename:path}")
def serve_static(filename: str):
    if filename.startswith("api/") or ".." in filename or filename.endswith((".py", ".env", ".toml", ".md")):
        raise HTTPException(status_code=404, detail="Not found.")
    resolved = (settings.web_dir / filename).resolve()
    try:
        resolved.relative_to(settings.web_dir.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Forbidden.") from exc
    if resolved.is_file():
        return FileResponse(str(resolved))
    raise HTTPException(status_code=404, detail="Static file not found.")
