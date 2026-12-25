# Tool Use, Function Calling & Sandboxing

## Tool Registry Pattern
Every tool exposed to an LLM must define:
1. A concise, unambiguous **name** (`safe_calculator`, `search_knowledge_base`).
2. A clear **description** explaining *when* to call it and *when not* to.
3. A typed **JSON Schema** describing required and optional parameters.
4. A **deterministic executor** returning structured JSON (`ok`, `data`, or `error`).

## Safe Execution Rules
- **Never use raw `eval()` or `exec()`** on LLM-generated math or code. Use a restricted AST parser allowing only arithmetic operators (`+`, `-`, `*`, `/`, `**`, `%`) and numeric literals.
- **Return actionable errors** inside the tool observation so the ReAct loop can self-correct rather than crashing the request.
- **Enforce strict step and timeout limits** (`max_steps=5`, per-tool timeout) to prevent infinite loops or runaway token spend.
- **Read-only vs write separation**: Gate mutating tools behind explicit user confirmation and audit logs.
