# Hybrid RAG & Context Engineering

## Why Hybrid Retrieval Beats Single-Signal Search
Pure lexical search (BM25) misses paraphrases and conceptual synonyms. Pure dense/semantic vectors can miss exact error codes, IDs, or model names. **Hybrid retrieval** combines BM25 lexical scoring with TF-IDF/embedding cosine similarity via **Reciprocal Rank Fusion (RRF)**:

`RRF(d) = sum(1 / (k + rank_i(d)))` with typical smoothing constant `k = 60`.

## Chunking Best Practices
- Split along Markdown headings first to preserve semantic boundaries.
- Target **180–350 tokens per chunk** with **10–15% overlap** so definitions and equations are not cut mid-sentence.
- Attach stable chunk IDs (`rag_and_context#c2`) so every claim in an LLM response can be verified against its exact source.

## Context Window Budgeting
Never dump every retrieved chunk into the prompt. Allocate an explicit token budget:
- System Policy & Tool Schemas: ~25%
- Retrieved Evidence Chunks: ~45%
- Conversation Memory (sliding window + rolling summary): ~20%
- Reserved Output Generation Headroom: ~10%

## MMR Diversity Reranking
**Maximal Marginal Relevance (MMR)** balances query relevance against inter-chunk redundancy so the context window covers distinct facts rather than five near-duplicate snippets.

## Context Compression
When chat history exceeds its budget, summarize older turns into key decisions/entities while preserving the last 2–4 raw turns verbatim.
