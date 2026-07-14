"""Text normalization and query-safety helpers."""

import json
import re
from .config import STOPWORDS, ARTIFACT_PHRASES, PROMPTA_FEWSHOT_EXAMPLES


def tokenize_simple(text: str):
    return re.findall(r"[A-Za-z0-9\-']+", str(text).lower())


def important_terms(text: str):
    out = []
    for token in tokenize_simple(text):
        if token in STOPWORDS:
            continue
        if len(token) <= 2 and not token.isdigit():
            continue
        out.append(token)
    return out


def protected_tokens(query: str):
    caps = re.findall(r"\b[A-Z]{2,}\b", str(query))
    nums = re.findall(r"\b\d{3,4}\b", str(query))
    alnum = re.findall(r"\b[A-Za-z]*\d+[A-Za-z0-9]*\b", str(query))
    tokens = re.findall(r"[A-Za-z0-9\-']+", str(query))
    rareish = [token for token in tokens if len(token) >= 7 and token.lower() not in STOPWORDS]
    return list(dict.fromkeys(caps + nums + alnum + rareish))


def is_artifact(text: str) -> bool:
    value = str(text).lower().strip()
    if not value:
        return True
    if len(value.split()) <= 1:
        return True
    return any(phrase in value for phrase in ARTIFACT_PHRASES)


def terrier_safe_query(query: str) -> str:
    query = str(query)
    for char in [":", "(", ")", "[", "]", "{", "}", '"', "^", "+", "~"]:
        query = query.replace(char, " ")
    query = re.sub(r"[^A-Za-z0-9\-\s']", " ", query)
    query = re.sub(r"\s+", " ", query).strip()
    return query


def sanitize_query(text: str, original_query: str = "", max_words: int = 20) -> str:
    if text is None:
        return ""
    text = str(text).strip()
    text = re.sub(r"```(?:json)?", "", text, flags=re.I).replace("```", "").strip()
    text = re.sub(r"^\s*[\-\*\•]\s*", "", text)
    text = re.sub(r"^\s*\d+[\).\:-]\s*", "", text)
    text = re.sub(
        r"(?i)^(query|answer|rewrite|reformulation|candidate|final query|keyword|keywords)\s*\d*\s*[:\-]\s*",
        "",
        text,
    )
    text = text.strip("\"'`.,; ")
    tokens = re.findall(r"[A-Za-z0-9\-']+", text)
    out, seen = [], set()
    for token in tokens:
        key = token.lower()
        if key not in seen:
            seen.add(key)
            out.append(token)
    query = " ".join(out).strip()
    if len(query.split()) > max_words:
        query = " ".join(query.split()[:max_words])
    query = terrier_safe_query(query)
    if is_artifact(query):
        return ""
    return query


def extract_candidate_list(text: str):
    text = str(text).strip()
    if not text:
        return []
    text = re.sub(r"```(?:json)?", "", text, flags=re.I).replace("```", "").strip()
    try:
        match = re.search(r"\[.*?\]", text, flags=re.S)
        if match:
            arr = json.loads(match.group(0))
            if isinstance(arr, list):
                return [str(x).strip() for x in arr if str(x).strip()]
    except Exception:
        pass

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    candidates = []
    for line in lines:
        line = re.sub(r"^\s*[\-\*\•]\s*", "", line)
        line = re.sub(r"^\s*\d+[\).\:-]\s*", "", line)
        line = re.sub(r"(?i)^(query|rewrite|reformulation|candidate|keyword|keywords)\s*\d*\s*[:\-]\s*", "", line)
        line = line.strip("\"'`,.; ")
        if not line:
            continue
        low = line.lower()
        if any(bad in low for bad in ["here are", "below are", "return only", "original query"]):
            continue
        candidates.append(line)

    if not candidates and "," in text:
        candidates = [x.strip() for x in text.split(",") if x.strip()]
    return candidates


def assert_no_fewshot_overlap(topics_df, dataset_name="dataset"):
    """Stop execution if a few-shot prompt exactly matches an evaluation topic."""
    topic_queries = {str(q).strip().lower() for q in topics_df["query"].tolist()}
    examples = {x["query"].strip().lower() for x in PROMPTA_FEWSHOT_EXAMPLES}
    overlap = sorted(topic_queries & examples)
    if overlap:
        raise ValueError(f"Few-shot examples overlap with evaluation topics in {dataset_name}: {overlap}")


def build_fewshot_block():
    return "\n\n".join(f"Query: {x['query']}\nKeywords: {x['keywords']}" for x in PROMPTA_FEWSHOT_EXAMPLES)
