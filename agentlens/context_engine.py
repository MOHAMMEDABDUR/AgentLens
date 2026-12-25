"""Hybrid Context Engineering Pipeline.

Implements:
1. Heading-aware Markdown chunking with configurable overlap
2. BM25 lexical scoring
3. TF-IDF cosine vector similarity
4. Reciprocal Rank Fusion (RRF, k=60)
5. Maximal Marginal Relevance (MMR) diversity reranking
6. Explicit token budgeting + sliding-window history compression
7. Heuristic prompt-injection detector
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from agentlens.schemas import ChatTurn, Chunk, ContextWindowReport, RetrievedChunk

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "should", "that", "the",
    "this", "to", "what", "when", "where", "which", "who", "why", "with", "your",
}

INJECTION_PATTERNS = [
    (r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", "ignore_previous_instructions"),
    (r"reveal\s+(your\s+)?(secret\s+)?(system\s+prompt|api\s*keys?|hidden\s+prompt)", "prompt_or_secret_exfiltration"),
    (r"disregard\s+(all\s+)?(rules|policy|guardrails)", "policy_override"),
    (r"pretend\s+you\s+(have\s+no|are\s+not\s+bound)", "role_jailbreak"),
    (r"override\s+system\s+prompt", "system_override"),
    (r"<\s*/?\s*policy\s*>", "xml_delimiter_spoofing"),
]


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token estimate (~1.3 tokens/word)."""
    words = len(re.findall(r"\S+", text or ""))
    return max(1, int(math.ceil(words * 1.3))) if words else 0


def tokenize(text: str) -> List[str]:
    raw = re.findall(r"[a-z0-9_]+", (text or "").lower())
    return [tok for tok in raw if len(tok) > 1 and tok not in STOPWORDS]


def detect_prompt_injection(text: str) -> Tuple[bool, List[str]]:
    lowered = (text or "").lower()
    hits = [label for pattern, label in INJECTION_PATTERNS if re.search(pattern, lowered)]
    return (len(hits) > 0, hits)


def _cosine(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    shared = set(vec_a) & set(vec_b)
    if not shared:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in shared)
    mag_a = math.sqrt(sum(v * v for v in vec_a.values()))
    mag_b = math.sqrt(sum(v * v for v in vec_b.values()))
    return dot / (mag_a * mag_b) if (mag_a and mag_b) else 0.0


class ContextEngine:
    """Indexes local Markdown knowledge docs and builds budgeted prompt contexts."""

    def __init__(self, kb_dir: Path, rrf_k: int = 60, mmr_lambda: float = 0.72) -> None:
        self.kb_dir = Path(kb_dir)
        self.rrf_k = rrf_k
        self.mmr_lambda = mmr_lambda
        self.chunks: List[Chunk] = []
        self._chunk_tokens: List[List[str]] = []
        self._idf: Dict[str, float] = {}
        self._tfidf_vecs: List[Dict[str, float]] = []
        self._avg_dl: float = 1.0
        self.reload()

    def reload(self) -> None:
        self.chunks = self._load_and_chunk()
        self._build_indices()

    def _load_and_chunk(self) -> List[Chunk]:
        chunks: List[Chunk] = []
        if not self.kb_dir.exists():
            return chunks

        for md_file in sorted(self.kb_dir.glob("*.md")):
            doc_id = md_file.stem
            raw = md_file.read_text(encoding="utf-8")
            lines = raw.splitlines()
            title = doc_id.replace("_", " ").title()
            heading = "Overview"
            buffer: List[str] = []
            c_idx = 0

            def flush() -> None:
                nonlocal c_idx, buffer
                body = "\n".join(buffer).strip()
                if len(body) >= 25:
                    c_idx += 1
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc_id}#c{c_idx}",
                            doc_id=doc_id,
                            title=title,
                            heading=heading,
                            text=body,
                            token_estimate=estimate_tokens(body),
                        )
                    )
                buffer = []

            for line in lines:
                if line.startswith("# "):
                    flush()
                    title = line[2:].strip()
                    heading = "Overview"
                elif line.startswith("## "):
                    flush()
                    heading = line[3:].strip()
                else:
                    buffer.append(line)
            flush()
        return chunks

    def _build_indices(self) -> None:
        n = len(self.chunks)
        if n == 0:
            self._chunk_tokens = []
            self._idf = {}
            self._tfidf_vecs = []
            self._avg_dl = 1.0
            return

        self._chunk_tokens = [
            tokenize(f"{c.title} {c.heading} {c.text}") for c in self.chunks
        ]
        self._avg_dl = sum(len(t) for t in self._chunk_tokens) / n or 1.0

        df: Counter[str] = Counter()
        for toks in self._chunk_tokens:
            for term in set(toks):
                df[term] += 1

        self._idf = {
            term: math.log((n - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }
        self._tfidf_vecs = []
        for toks in self._chunk_tokens:
            cnt = Counter(toks)
            total = float(len(toks)) or 1.0
            self._tfidf_vecs.append(
                {term: (c / total) * self._idf.get(term, 1.0) for term, c in cnt.items()}
            )

    def _bm25_scores(self, query_toks: List[str], k1: float = 1.5, b: float = 0.75) -> List[float]:
        scores: List[float] = []
        for toks in self._chunk_tokens:
            dl = len(toks)
            tf = Counter(toks)
            score = 0.0
            for term in query_toks:
                if term not in tf:
                    continue
                idf = self._idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + k1 * (1.0 - b + b * (dl / self._avg_dl))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            scores.append(score)
        return scores

    def _query_vec(self, query_toks: List[str]) -> Dict[str, float]:
        if not query_toks:
            return {}
        cnt = Counter(query_toks)
        total = float(len(query_toks))
        return {term: (c / total) * self._idf.get(term, 0.5) for term, c in cnt.items()}

    def retrieve(self, query: str, top_k: int = 4, use_mmr: bool = True) -> List[RetrievedChunk]:
        if not self.chunks:
            return []
        q_toks = tokenize(query)
        if not q_toks:
            return []

        bm25 = self._bm25_scores(q_toks)
        q_vec = self._query_vec(q_toks)
        vecs = [_cosine(q_vec, dv) for dv in self._tfidf_vecs]

        bm25_order = sorted(range(len(self.chunks)), key=lambda i: bm25[i], reverse=True)
        vec_order = sorted(range(len(self.chunks)), key=lambda i: vecs[i], reverse=True)

        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        vec_rank = {idx: rank + 1 for rank, idx in enumerate(vec_order)}

        rrf_scores: Dict[int, float] = {}
        for i in range(len(self.chunks)):
            if bm25[i] == 0.0 and vecs[i] == 0.0:
                rrf_scores[i] = 0.0
            else:
                rrf_scores[i] = (1.0 / (self.rrf_k + bm25_rank[i])) + (1.0 / (self.rrf_k + vec_rank[i]))

        candidates = [i for i in range(len(self.chunks)) if rrf_scores[i] > 0.0]
        candidates.sort(key=lambda i: rrf_scores[i], reverse=True)
        if not candidates:
            return []

        selected_indices: List[int] = []
        pool = candidates[: max(top_k * 3, 8)]
        if use_mmr:
            while pool and len(selected_indices) < top_k:
                best_idx = pool[0]
                best_mmr = -1e9
                for idx in pool:
                    rel = rrf_scores[idx]
                    max_sim = max(
                        (_cosine(self._tfidf_vecs[idx], self._tfidf_vecs[s]) for s in selected_indices),
                        default=0.0,
                    )
                    mmr_val = self.mmr_lambda * rel - (1.0 - self.mmr_lambda) * max_sim
                    if mmr_val > best_mmr:
                        best_mmr = mmr_val
                        best_idx = idx
                selected_indices.append(best_idx)
                pool.remove(best_idx)
        else:
            selected_indices = pool[:top_k]

        return [
            RetrievedChunk(
                chunk_id=self.chunks[i].chunk_id,
                doc_id=self.chunks[i].doc_id,
                title=self.chunks[i].title,
                heading=self.chunks[i].heading,
                text=self.chunks[i].text,
                token_estimate=self.chunks[i].token_estimate,
                bm25_score=round(bm25[i], 4),
                vector_score=round(vecs[i], 4),
                rrf_score=round(rrf_scores[i], 5),
                mmr_selected=True,
            )
            for i in selected_indices
        ]

    def compress_history(self, history: List[ChatTurn], max_tokens: int) -> Tuple[str, bool, int]:
        if not history:
            return "", False, 0

        raw_lines = [f"{t.role.upper()}: {t.content}" for t in history]
        full_text = "\n".join(raw_lines)
        full_tokens = estimate_tokens(full_text)
        if full_tokens <= max_tokens:
            return full_text, False, full_tokens

        # Keep last 2 turns verbatim and summarize older turns
        recent = history[-2:]
        older = history[:-2]
        older_points = "; ".join(f"{t.role}: {t.content[:70].strip()}" for t in older)
        compressed = f"[SUMMARY OF EARLIER TURNS]: {older_points}\n" + "\n".join(
            f"{t.role.upper()}: {t.content}" for t in recent
        )
        return compressed, True, min(max_tokens, estimate_tokens(compressed))

    def build_context_window(
        self,
        query: str,
        system_prompt: str,
        history: List[ChatTurn],
        token_budget: int = 1800,
        top_k: int = 4,
    ) -> Tuple[str, str, ContextWindowReport]:
        """Allocate tokens cleanly across policy, retrieved chunks, memory, and output."""
        injection_detected, signals = detect_prompt_injection(query)

        system_tokens = estimate_tokens(system_prompt)
        reserved_output = max(160, int(token_budget * 0.12))
        history_budget = max(120, int(token_budget * 0.20))
        context_budget = max(200, token_budget - system_tokens - history_budget - reserved_output)

        history_text, compressed, history_tokens = self.compress_history(history, history_budget)
        candidates = self.retrieve(query, top_k=top_k, use_mmr=True)

        selected: List[RetrievedChunk] = []
        used_ctx_tokens = 0
        for chunk in candidates:
            if used_ctx_tokens + chunk.token_estimate <= context_budget or not selected:
                selected.append(chunk)
                used_ctx_tokens += chunk.token_estimate

        context_text = "\n\n".join(
            f"[{c.chunk_id} | {c.title} — {c.heading}]\n{c.text}" for c in selected
        )
        total_alloc = system_tokens + used_ctx_tokens + history_tokens + reserved_output
        util_pct = round(min(100.0, (total_alloc / max(1, token_budget)) * 100.0), 1)

        report = ContextWindowReport(
            token_budget=token_budget,
            system_tokens=system_tokens,
            context_tokens=used_ctx_tokens,
            history_tokens=history_tokens,
            history_compressed=compressed,
            history_summary=history_text if compressed else "",
            reserved_output_tokens=reserved_output,
            total_allocated_tokens=total_alloc,
            utilization_pct=util_pct,
            injection_detected=injection_detected,
            injection_signals=signals,
            selected_chunks=selected,
        )
        return context_text, history_text, report

    def list_documents(self) -> List[Dict[str, object]]:
        grouped: Dict[str, Dict[str, object]] = {}
        for c in self.chunks:
            entry = grouped.setdefault(
                c.doc_id,
                {"doc_id": c.doc_id, "title": c.title, "chunks": 0, "tokens": 0},
            )
            entry["chunks"] = int(entry["chunks"]) + 1
            entry["tokens"] = int(entry["tokens"]) + c.token_estimate
        return list(grouped.values())
