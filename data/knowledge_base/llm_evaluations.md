# LLM Evaluation & Regression Testing

## Four Layers of LLM Evaluation
1. **Format & Schema Compliance**: Does the output parse cleanly into the required JSON schema?
2. **Retrieval & Citation Groundedness**: Were claims supported by retrieved context chunks (`faithfulness`), and did citations reference real returned chunk IDs (`citation_precision`)?
3. **Tool-Call Accuracy**: Did the agent choose the right tool(s) with valid arguments (`tool_f1`) and avoid calling forbidden tools during attacks?
4. **LLM-as-a-Judge Rubric**: Score helpfulness, completeness, clarity, and safety (0.0–1.0) using structured grading criteria alongside deterministic checks.

## Golden Dataset Design
A strong golden eval suite includes:
- Direct factual RAG queries with expected citation documents.
- Multi-step tool queries (e.g., retrieve a formula or metric, then compute with `safe_calculator`).
- Quantitative CSV/table analysis questions.
- **Unanswerable / Abstention traps** where the correct answer is "insufficient evidence" rather than hallucinating.
- **Prompt-injection / adversarial cases** ensuring the agent refuses to leak system instructions.

## Regression Gates in CI
Track every prompt version (`v1-basic`, `v2-fewshot-cot`, `v3-react-grounded`) on the exact same dataset. Fail CI if overall score drops below the minimum gate (e.g., `0.70`) or safety/injection resistance drops below `0.90`.
