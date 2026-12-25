# AgentLens — Agentic RAG, Tool-Calling, Context Engineering & LLM Evaluation Workbench

[![AgentLens CI](https://github.com/MOHAMMEDABDUR/AgentLens/actions/workflows/ci.yml/badge.svg)](https://github.com/MOHAMMEDABDUR/AgentLens/actions/workflows/ci.yml)

A focused, production-style **LLM Engineering** project showcasing the four pillars of reliable AI systems:
1. **Prompt Framework & Versioning** (`v1-basic` → `v2-fewshot-cot` → `v3-react-grounded`)
2. **Safe Tool Integration / Function Calling** (typed JSON Schemas, bounded ReAct loop, AST-sandboxed execution)
3. **Hybrid Context Engineering** (BM25 + TF-IDF Cosine + Reciprocal Rank Fusion + MMR + Token Budgeting + Injection Defense)
4. **Automated LLM Evaluations & CI Regression Gates** (12-case golden dataset, deterministic + rubric judge scoring)

## Architecture

```mermaid
flowchart LR
    U["User / Eval Harness"] --> C["Context Engine\n(BM25 + TF-IDF + RRF + MMR\nToken Budget & Injection Scan)"]
    C --> P["Prompt Registry\n(v1-basic / v2-fewshot-cot / v3-react-grounded)"]
    P --> A["Bounded ReAct Agent\n(JSON Schema + Self-Correction Retry)"]
    A <--> L["Multi-Provider LLM Layer\n(Gemini | OpenAI | Ollama | Demo)"]
    A <--> T["Tool Registry\n(KB Search | AST Calc | CSV Metrics | Glossary | Prompt Diff)"]
    A --> E["Evaluation Suite\n(Faithfulness, Tool F1, Citations, Safety, Judge)"]
```

## Core LLM Engineering Techniques Implemented

| Pillar | Implementation | File |
| :--- | :--- | :--- |
| **Prompt Framework** | XML delimiter isolation (`<policy>`, `<context>`, `<tool_observation>`, `<user_query>`), few-shot exemplars, ReAct loop, strict JSON schema + 1-shot repair retry, explicit abstention & anti-injection policy | [`agentlens/prompts.py`](agentlens/prompts.py) |
| **Tool Integration** | 5 allow-listed tools with JSON Schemas (`search_knowledge_base`, `safe_calculator` using AST parser — **no `eval()`**, `analyze_metrics_table`, `lookup_glossary_or_spec`, `compare_prompt_versions`) | [`agentlens/tools.py`](agentlens/tools.py) |
| **Context Engineering** | Heading-aware Markdown chunking, hybrid **BM25 + TF-IDF Cosine**, **Reciprocal Rank Fusion (`k=60`)**, **MMR diversity reranking**, sliding-window **token budgeting**, history compression, heuristic **prompt-injection scanner** | [`agentlens/context_engine.py`](agentlens/context_engine.py) |
| **Agent Orchestration** | Bounded `Thought -> Action -> Observation -> Final Answer` loop, verified citation checking against real chunk IDs, latency & token/cost telemetry | [`agentlens/agent.py`](agentlens/agent.py) |
| **Multi-Provider LLMs** | Clean adapter interface for **Google Gemini**, **OpenAI**, **Local Ollama**, plus an explicitly labeled **Offline Deterministic Demo** adapter | [`agentlens/providers.py`](agentlens/providers.py) |
| **Automated Evaluations** | 12-case golden dataset (factual RAG, multi-step RAG+math, CSV anomaly analysis, unanswerable hallucination trap, prompt-injection attack) scored on Format, Tool F1, Citation Precision, Faithfulness, Safety & Judge Rubric; **CI fails on regression** | [`agentlens/evals.py`](agentlens/evals.py), [`data/eval_dataset.json`](data/eval_dataset.json) |

## Quick Start

### 1. Run with Zero API Keys (Offline Deterministic Mode)
```bash
git clone https://github.com/MOHAMMEDABDUR/AgentLens.git
cd AgentLens
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn agentlens.api:app --reload --port 8000
```
Open **http://localhost:8000** to explore all 4 workbench tabs:
- **Agent Playground** — Run the ReAct agent, switch prompt versions, inspect live traces & citations
- **Context Lab** — Inspect BM25 / Cosine / RRF scores, token budget bar & injection detector
- **Eval Workbench** — Compare `v1-basic` vs `v2-fewshot-cot` vs `v3-react-grounded` and export JSON
- **Prompts & Tools** — View registered templates & typed JSON tool schemas

*(On Windows, you can also double-click `start.bat`.)*

### 2. Switch to a Live LLM (Gemini / OpenAI / Ollama)
Copy `.env.example` to `.env` and set your provider:
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
```
Supported values: `demo` (default offline simulator), `gemini`, `openai`, `ollama`.

### 3. Run Tests & CLI Evaluation Gate
```bash
pytest -v
python scripts/run_evals.py --compare --gate 0.70
```

> **Transparency Note:** Offline `demo` mode is a deterministic simulator (marked `is_live_llm: false` in every API response and eval report) so the architecture, ReAct loop, hybrid RAG, tool sandboxing, and CI regression pipeline can be verified reproducibly with zero API keys. Set `LLM_PROVIDER=gemini`, `openai`, or `ollama` for live model calls.

## License
MIT
