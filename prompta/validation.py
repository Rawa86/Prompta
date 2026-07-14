"""Candidate validation, scoring, and weighting."""

import numpy as np
from .generation import context_terms_from_docs
from .text import important_terms, protected_tokens, is_artifact, sanitize_query


def anchor_ratio(original_query: str, candidate_query: str) -> float:
    q_terms = set(important_terms(original_query))
    c_terms = set(important_terms(candidate_query))
    if not q_terms:
        return 1.0
    return len(q_terms & c_terms) / len(q_terms)


def protected_preserved(original_query: str, candidate_query: str) -> bool:
    c_lower = str(candidate_query).lower()
    return all(token.lower() in c_lower for token in protected_tokens(original_query))


def drift_penalty(original_query: str, candidate_query: str) -> float:
    q_terms = set(important_terms(original_query))
    c_terms = set(important_terms(candidate_query))
    if not c_terms:
        return 1.0
    overlap = len(q_terms & c_terms)
    novel = len(c_terms - q_terms)
    preservation_loss = 1 - overlap / max(1, len(q_terms))
    novelty = novel / max(1, len(c_terms))
    penalty = preservation_loss + 0.35 * novelty
    if not protected_preserved(original_query, candidate_query):
        penalty += 1.0
    return penalty


def bm25_proxy_score(run_df, k: int = 20) -> float:
    if run_df is None or len(run_df) == 0:
        return -1e9
    top = run_df.head(k)
    score_sum = float(top["score"].sum())
    score_max = float(top["score"].max())
    score_mean = float(top["score"].mean())
    return np.log1p(score_sum) + 0.22 * np.log1p(score_max) + 0.12 * np.log1p(score_mean)


def top_doc_overlap(run_a, run_b, k: int = 20) -> float:
    a = set(run_a.head(k)["docno"].astype(str))
    b = set(run_b.head(k)["docno"].astype(str))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a)


def context_alignment_score(candidate_query: str, docs: list) -> float:
    context = set(context_terms_from_docs(docs, top_n=30))
    terms = set(important_terms(candidate_query))
    if not terms or not context:
        return 0.0
    return len(terms & context) / len(terms)


def valid_candidate(original_query: str, candidate_query: str) -> bool:
    if not candidate_query or is_artifact(candidate_query):
        return False
    if candidate_query.lower().strip() == original_query.lower().strip():
        return True
    if not protected_preserved(original_query, candidate_query):
        return False
    if anchor_ratio(original_query, candidate_query) < 0.60:
        return False
    if drift_penalty(original_query, candidate_query) > 0.80:
        return False
    if len(important_terms(candidate_query)) > len(important_terms(original_query)) + 8:
        return False
    return True


def selector_score(original_query: str, candidate_query: str, run_df, docs: list):
    proxy = bm25_proxy_score(run_df, k=20)
    anchor = anchor_ratio(original_query, candidate_query)
    drift = drift_penalty(original_query, candidate_query)
    context = context_alignment_score(candidate_query, docs)
    extra_len = max(0, len(important_terms(candidate_query)) - len(important_terms(original_query)))
    score = proxy + 3.4 * anchor + 2.2 * context - 2.4 * drift - 0.05 * extra_len
    return score, proxy, anchor, drift, context, extra_len


def collect_scored_candidates(original_query: str, candidates: list, docs: list, retriever):
    scored = []
    original_run = retriever.safe_search(original_query, fallback_query=original_query)
    score, proxy, anchor, drift, context, extra_len = selector_score(original_query, original_query, original_run, docs)
    original_row = {
        "candidate": original_query,
        "run": original_run,
        "selector_score": score,
        "proxy": proxy,
        "anchor_ratio": anchor,
        "drift_penalty": drift,
        "context_alignment": context,
        "extra_len": extra_len,
        "overlap_with_original": 1.0,
        "fusion_weight": 1.00,
        "is_original": True,
    }
    scored.append(original_row)
    seen = {original_query.lower().strip()}

    for candidate in candidates:
        candidate = sanitize_query(candidate, original_query, max_words=20)
        key = candidate.lower().strip()
        if not key or key in seen:
            continue
        seen.add(key)
        if not valid_candidate(original_query, candidate):
            continue
        run = retriever.safe_search(candidate, fallback_query=original_query)
        if run is None or len(run) == 0:
            continue
        overlap = top_doc_overlap(original_run, run, k=20)
        anchor_tmp = anchor_ratio(original_query, candidate)
        if anchor_tmp >= 0.85:
            min_overlap = 0.06
        elif anchor_tmp >= 0.70:
            min_overlap = 0.10
        else:
            min_overlap = 0.16
        if overlap < min_overlap:
            continue
        score, proxy, anchor, drift, context, extra_len = selector_score(original_query, candidate, run, docs)
        delta = score - original_row["selector_score"]
        weight = 0.35 + 0.45 * anchor + 0.40 * context + 0.30 * overlap - 0.25 * drift
        if delta > 0:
            weight += min(0.35, delta)
        weight = float(np.clip(weight, 0.30, 1.45))
        scored.append({
            "candidate": candidate,
            "run": run,
            "selector_score": score,
            "proxy": proxy,
            "anchor_ratio": anchor,
            "drift_penalty": drift,
            "context_alignment": context,
            "extra_len": extra_len,
            "overlap_with_original": overlap,
            "fusion_weight": weight,
            "is_original": False,
        })

    originals = [row for row in scored if row["is_original"]]
    rewrites = [row for row in scored if not row["is_original"]]
    rewrites = sorted(
        rewrites,
        key=lambda x: (-x["selector_score"], -x["context_alignment"], -x["overlap_with_original"], x["drift_penalty"]),
    )[:8]
    return sorted(originals + rewrites, key=lambda x: x["selector_score"], reverse=True)
