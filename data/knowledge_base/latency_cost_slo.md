# Latency, Token Cost & Reliability SLOs

## Target Service-Level Objectives
- **Interactive RAG Q&A P50 latency**: <= 900 ms
- **Interactive RAG Q&A P95 latency**: <= 2400 ms
- **Multi-step ReAct Agent P95 latency**: <= 4500 ms
- **JSON Schema parse success rate**: >= 99% (with 1 automatic repair retry)
- **Monthly eval faithfulness target**: >= 0.85

## Cost Optimization Levers
- Prompt caching for stable system policies and tool schemas.
- Model routing: send simple classification/routing to lightweight fast models (e.g., Flash/Mini) and complex reasoning to larger models.
- Strict token budgeting + deduplicated MMR chunks cut average input tokens by 25–40% without lowering accuracy.
- Approximate per-1k-token pricing baseline used in offline telemetry: Gemini Flash input `$0.0001` / output `$0.0004`, GPT-4o-mini input `$0.00015` / output `$0.0006`, Ollama local `$0.00`.
