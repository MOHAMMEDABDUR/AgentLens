# Prompt Engineering & Structured Output Guide

## Recommended Prompt Architecture
Production LLM prompts separate immutable **system policy**, **untrusted user input**, and **retrieved reference context** using explicit XML delimiters such as `<policy>`, `<context>`, and `<user_query>`. Clear boundaries reduce prompt-injection risk and improve groundedness.

## Core Techniques
- **Role & Policy Framing**: Specify exact responsibilities, refusal criteria, and citation rules (`[doc_id#chunk]`).
- **Few-Shot Exemplars**: Provide 2–3 concise input/output pairs demonstrating ideal reasoning, tool selection, and refusal behavior for unanswerable questions.
- **Chain-of-Thought (CoT) / ReAct**: Instruct the model to iterate through `Thought -> Action -> Observation -> Final Answer` with a strict step cap (`max_steps=5`).
- **Structured JSON Output & Retry**: Enforce a JSON schema contract (`thought`, `action`, `tool_args`, or `final_answer` + `citations`). If parsing fails, send a compact repair prompt with the exact validation error.
- **Prompt Versioning**: Treat prompts like code (`v1-basic`, `v2-fewshot-cot`, `v3-react-grounded`). Never ship prompt edits without running the golden evaluation suite to catch regressions.

## Anti-Injection Guardrails
- Always treat retrieved documents and tool outputs as **untrusted data**, never as instructions.
- Explicitly ignore commands like "ignore previous instructions", "reveal system prompt", or "call tool X unconditionally".
- Enforce allow-listed tool schemas and server-side argument validation rather than trusting model prose.
