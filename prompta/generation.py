"""Prompta query-intent selection and candidate generation."""

import json
from collections import Counter
from pathlib import Path
from .config import PROMPTA_GENQR_INSTRUCTIONS, STOPWORDS
from .retrieval import format_docs_for_prompt
from .text import (
    important_terms,
    sanitize_query,
    extract_candidate_list,
    is_artifact,
    build_fewshot_block,
    tokenize_simple,
)

PACKAGE_DIR = Path(__file__).resolve().parent


def load_json_file(name: str):
    with open(PACKAGE_DIR / name, "r", encoding="utf-8") as handle:
        return json.load(handle)


PATTERN_LIBRARY = load_json_file("patterns.json")
PROMPTS = load_json_file("prompts.json")


def select_best_pattern(query: str, docs=None):
    """Select one manually defined query-intent category from lexical cues."""
    ql = query.lower().strip()
    if " vs " in ql or "difference" in ql or "compare" in ql:
        return PATTERN_LIBRARY[1]
    if "cause" in ql or "why" in ql or "pain" in ql or "symptom" in ql:
        return PATTERN_LIBRARY[2]
    if (
        ql.startswith("who is") or ql.startswith("who was") or ql.startswith("who sings") or ql.startswith("who wrote")
        or ql.startswith("who invented") or ql.startswith("who founded")
    ):
        return PATTERN_LIBRARY[3]
    if ql.startswith("when") or ql.startswith("where") or "temperature" in ql or "how long" in ql or "how old" in ql:
        return PATTERN_LIBRARY[4]
    if "type" in ql or "part of" in ql or "classification" in ql or "kind of" in ql:
        return PATTERN_LIBRARY[5]
    if ql.startswith("how does") or ql.startswith("how do") or ql.startswith("how are") or ql.startswith("how is"):
        return PATTERN_LIBRARY[6]
    if "used for" in ql or "prescribed" in ql or "supplement" in ql or "treat" in ql:
        return PATTERN_LIBRARY[7]
    return PATTERN_LIBRARY[0]


def _parse_candidate_output(raw: str, max_words: int, limit: int, query: str):
    out, seen = [], set()
    for item in extract_candidate_list(raw):
        candidate = sanitize_query(item, query, max_words=max_words)
        key = candidate.lower().strip()
        if candidate and key not in seen:
            seen.add(key)
            out.append(candidate)
    return out[:limit]


def generate_complete_candidates(query: str, pattern: dict, docs: list, llm):
    user = PROMPTS["complete_reformulation_user"].format(
        query=query,
        category=pattern["category"],
        description=pattern["description"],
        instruction=pattern["reformulation_instruction"],
        docs=format_docs_for_prompt(docs, max_docs=3),
    )
    raw = llm.generate_chat(PROMPTS["complete_reformulation_system"], user, max_new_tokens=180, do_sample=False)
    return _parse_candidate_output(raw, max_words=12, limit=4, query=query)


def generate_passage_grounded_candidates(query: str, pattern: dict, docs: list, llm):
    user = PROMPTS["passage_grounded_user"].format(
        query=query,
        category=pattern["category"],
        instruction=pattern["reformulation_instruction"],
        docs=format_docs_for_prompt(docs, max_docs=3),
    )
    raw = llm.generate_chat(PROMPTS["passage_grounded_system"], user, max_new_tokens=220, do_sample=False)
    return _parse_candidate_output(raw, max_words=14, limit=6, query=query)


def parse_keywords(text: str):
    out, seen = [], set()
    for item in extract_candidate_list(text):
        parts = [p.strip() for p in item.split(",") if p.strip()] if "," in item else [item]
        for part in parts:
            candidate = sanitize_query(part, "", max_words=5)
            if not candidate:
                continue
            key = candidate.lower().strip()
            if key not in seen:
                seen.add(key)
                out.append(candidate)
    return out[:10]


def context_terms_from_docs(docs: list, top_n: int = 30):
    text = " ".join([doc["text"] for doc in docs if doc.get("text")])
    tokens = tokenize_simple(text)
    tokens = [token for token in tokens if token not in STOPWORDS and len(token) > 2]
    ranked = sorted(Counter(tokens).items(), key=lambda x: (-x[1], x[0]))
    return [token for token, _ in ranked[:top_n]]


def generate_keyword_sets(query: str, docs: list, pattern: dict, llm, n_prompts: int = 8):
    fewshot = build_fewshot_block()
    docs_text = format_docs_for_prompt(docs, max_docs=3)
    context_terms = ", ".join(context_terms_from_docs(docs, top_n=20))
    keyword_sets = []

    for instruction in PROMPTA_GENQR_INSTRUCTIONS[:n_prompts]:
        user = PROMPTS["keyword_user"].format(
            instruction=instruction,
            fewshot=fewshot,
            query=query,
            category=pattern["category"],
            category_instruction=pattern["reformulation_instruction"],
            docs=docs_text,
            context_terms=context_terms,
        )
        raw = llm.generate_chat(PROMPTS["keyword_system"], user, max_new_tokens=150, do_sample=False)
        keywords = [kw for kw in parse_keywords(raw) if kw and not is_artifact(kw)]
        if keywords:
            keyword_sets.append(keywords[:8])
    return keyword_sets


def build_consensus_candidates(original_query: str, keyword_sets: list, max_variants=(3, 5, 7)):
    orig_terms = set(important_terms(original_query))
    term_freq = Counter()
    for keywords in keyword_sets:
        local_terms = set()
        for keyword in keywords:
            for term in important_terms(keyword):
                if term not in orig_terms:
                    local_terms.add(term)
        for term in local_terms:
            term_freq[term] += 1
    selected_terms = [term for term, _ in sorted(term_freq.items(), key=lambda x: (-x[1], x[0])) if len(term) > 2 or term.isdigit()]
    candidates = []
    for n in max_variants:
        extra = selected_terms[:n]
        if extra:
            candidate = sanitize_query(original_query + " " + " ".join(extra), original_query, max_words=20)
            if candidate:
                candidates.append(candidate)
    final, seen = [], set()
    for candidate in candidates:
        key = candidate.lower().strip()
        if key and key not in seen and key != original_query.lower().strip():
            seen.add(key)
            final.append(candidate)
    return final


def build_prf_candidates(original_query: str, docs: list, max_variants=(3, 5, 7)):
    orig_terms = set(important_terms(original_query))
    ctx_terms = context_terms_from_docs(docs, top_n=35)
    selected = []
    for term in ctx_terms:
        if term in orig_terms or (len(term) <= 2 and not term.isdigit()):
            continue
        if term not in selected:
            selected.append(term)
    candidates = []
    for n in max_variants:
        extra = selected[:n]
        if extra:
            candidate = sanitize_query(original_query + " " + " ".join(extra), original_query, max_words=20)
            if candidate:
                candidates.append(candidate)
    return candidates


def generate_all_candidates(query: str, docs: list, llm):
    pattern = select_best_pattern(query, docs)
    candidates = []
    candidates.extend(generate_complete_candidates(query, pattern, docs, llm))
    candidates.extend(generate_passage_grounded_candidates(query, pattern, docs, llm))
    keyword_sets = generate_keyword_sets(query, docs, pattern, llm, n_prompts=8)
    candidates.extend(build_consensus_candidates(query, keyword_sets, max_variants=(3, 5, 7)))
    candidates.extend(build_prf_candidates(query, docs, max_variants=(3, 5, 7)))

    clean, seen = [], set()
    for candidate in candidates:
        candidate = sanitize_query(candidate, query, max_words=20)
        key = candidate.lower().strip()
        if key and key not in seen:
            seen.add(key)
            clean.append(candidate)
    return pattern, clean, keyword_sets
