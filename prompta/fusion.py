"""Append-style expansion, reciprocal-rank fusion, and weighted score fusion."""

from collections import defaultdict
import re
import numpy as np
import pandas as pd
from .config import RRF_K, STOPWORDS
from .text import important_terms, terrier_safe_query


def build_prompta_append_query(original_query: str, scored_candidates: list,
                               max_extra_terms: int = 24, max_total_terms: int = 40) -> str:
    orig_terms = important_terms(original_query)
    orig_set = set(orig_terms)
    term_scores = defaultdict(float)

    for row in scored_candidates:
        if row.get("is_original", False):
            continue
        candidate_weight = (
            float(row.get("fusion_weight", 1.0))
            + 0.25 * float(row.get("context_alignment", 0.0))
            + 0.20 * float(row.get("overlap_with_original", 0.0))
            - 0.20 * float(row.get("drift_penalty", 0.0))
            + 0.02 * max(0.0, float(row.get("selector_score", 0.0)))
        )
        candidate_weight = max(0.05, candidate_weight)
        for token in important_terms(row["candidate"]):
            if token in orig_set or token in STOPWORDS:
                continue
            if len(token) <= 2 and not token.isdigit():
                continue
            term_scores[token] += candidate_weight

    extra_terms = [term for term, _ in sorted(term_scores.items(), key=lambda x: (-x[1], x[0]))][:max_extra_terms]
    combined = original_query + " " + " ".join(extra_terms)
    tokens = re.findall(r"[A-Za-z0-9\-']+", combined)
    out, seen = [], set()
    for token in tokens:
        key = token.lower()
        if key not in seen:
            seen.add(key)
            out.append(token)
    return terrier_safe_query(" ".join(out[:max_total_terms]))


def prompta_rrf_fuse(scored_candidates: list, qid: str, rrf_k: int = RRF_K, max_docs: int = 1000) -> pd.DataFrame:
    doc_scores = defaultdict(float)
    for cand_row in scored_candidates:
        run = cand_row["run"].head(max_docs).copy()
        for local_rank, (_, row) in enumerate(run.iterrows(), start=1):
            doc_scores[str(row["docno"])] += 1.0 / (rrf_k + local_rank)
    if not doc_scores:
        original = [r for r in scored_candidates if r["is_original"]][0]["run"].copy()
        original["qid"] = str(qid)
        return original[["qid", "docno", "score", "rank"]]
    fused = pd.DataFrame([{"qid": str(qid), "docno": docno, "score": score} for docno, score in doc_scores.items()])
    fused = fused.sort_values("score", ascending=False).head(max_docs).reset_index(drop=True)
    fused["rank"] = np.arange(len(fused))
    return fused[["qid", "docno", "score", "rank"]]


def prompta_weighted_score_fuse(scored_candidates: list, qid: str, max_docs: int = 1000) -> pd.DataFrame:
    doc_scores = defaultdict(float)
    for cand_row in scored_candidates:
        run = cand_row["run"].head(max_docs).copy()
        if len(run) == 0:
            continue
        weight = cand_row.get("fusion_weight", 1.0)
        max_score = float(run["score"].max())
        min_score = float(run["score"].min())
        denom = max(max_score - min_score, 1e-9)
        for _, row in run.iterrows():
            norm_score = (float(row["score"]) - min_score) / denom
            doc_scores[str(row["docno"])] += weight * norm_score
    if not doc_scores:
        original = [r for r in scored_candidates if r["is_original"]][0]["run"].copy()
        original["qid"] = str(qid)
        return original[["qid", "docno", "score", "rank"]]
    fused = pd.DataFrame([{"qid": str(qid), "docno": docno, "score": score} for docno, score in doc_scores.items()])
    fused = fused.sort_values("score", ascending=False).head(max_docs).reset_index(drop=True)
    fused["rank"] = np.arange(len(fused))
    return fused[["qid", "docno", "score", "rank"]]
