"""GenQREnsemble and GenQRFusion-RRF baseline used for controlled comparison."""

from collections import defaultdict
import json
import numpy as np
import pandas as pd
from prompta.text import sanitize_query, extract_candidate_list, important_terms, terrier_safe_query

GENQR_INSTRUCTIONS = [
    "Improve the search effectiveness by suggesting expansion terms for the query",
    "Recommend expansion terms for the query to improve search results",
    "Improve the search effectiveness by suggesting useful expansion terms for the query",
    "Maximize search utility by suggesting relevant expansion phrases for the query",
    "Enhance search efficiency by proposing valuable terms to expand the query",
    "Elevate search performance by recommending relevant expansion phrases for the query",
    "Boost the search accuracy by providing helpful expansion terms to enrich the query",
    "Increase the search efficacy by offering beneficial expansion keywords for the query",
    "Optimize search results by suggesting meaningful expansion terms to enhance the query",
    "Enhance search outcomes by recommending beneficial expansion terms to supplement the query",
]


def genqr_deduplicate_keywords(keywords, original_query, max_keywords=40):
    original_terms = set(important_terms(original_query))
    cleaned, seen = [], set()
    for keyword in keywords:
        phrase = sanitize_query(keyword, "", max_words=5)
        if not phrase:
            continue
        terms = important_terms(phrase)
        if not terms or set(terms).issubset(original_terms):
            continue
        key = phrase.lower().strip()
        if key not in seen:
            seen.add(key)
            cleaned.append(phrase)
    return cleaned[:max_keywords]


def genqr_build_expanded_query(original_query, keywords, max_terms=32):
    combined = terrier_safe_query(original_query) + " " + " ".join(keywords)
    tokens = combined.split()
    out, seen = [], set()
    for token in tokens:
        key = token.lower()
        if key not in seen:
            seen.add(key)
            out.append(token)
    return terrier_safe_query(" ".join(out[:max_terms]))


def genqr_extract_keywords(raw_text):
    keywords = []
    for item in extract_candidate_list(raw_text):
        if "," in item:
            keywords.extend([x.strip() for x in item.split(",") if x.strip()])
        else:
            keywords.append(item)
    return keywords


def genqr_rrf_fuse(runs, qid, rrf_k=40, max_docs=1000):
    doc_scores = defaultdict(float)
    for run in runs:
        run = run.head(max_docs).copy()
        for local_rank, (_, row) in enumerate(run.iterrows(), start=1):
            doc_scores[str(row["docno"])] += 1.0 / (rrf_k + local_rank)
    if not doc_scores:
        return pd.DataFrame(columns=["qid", "docno", "score", "rank"])
    fused = pd.DataFrame([{"qid": str(qid), "docno": docno, "score": score} for docno, score in doc_scores.items()])
    fused = fused.sort_values("score", ascending=False).head(max_docs).reset_index(drop=True)
    fused["rank"] = np.arange(len(fused))
    return fused[["qid", "docno", "score", "rank"]]


class GenQREnsembleGenerator:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm

    def generate_keywords_for_instruction(self, query, instruction, n_keywords=6):
        system = """
You are an expert in sparse lexical information retrieval.
Return only keyword phrases.
""".strip()
        user = f"""
{instruction}:

Query:
{query}

Generate {n_keywords} useful keyword phrases.

Rules:
- Return only a comma-separated list.
- No explanation.
- No numbering.
- No full sentences.
- Preserve the original intent.
- Use BM25-friendly expansion terms.
- Each phrase should be short, usually 1 to 4 words.
""".strip()
        raw = self.llm.generate_chat(system, user, max_new_tokens=120, do_sample=False)
        keywords = genqr_deduplicate_keywords(genqr_extract_keywords(raw), query, max_keywords=n_keywords)
        return keywords, raw

    def generate_all_keyword_sets(self, query, n_keywords_per_instruction=6):
        keyword_sets, raw_outputs = [], []
        for instruction in GENQR_INSTRUCTIONS:
            keywords, raw = self.generate_keywords_for_instruction(query, instruction, n_keywords=n_keywords_per_instruction)
            keyword_sets.append(keywords)
            raw_outputs.append({"instruction": instruction, "keywords": keywords, "raw": raw})
        return keyword_sets, raw_outputs

    def run_topics(self, topics_df, out_prefix="dataset"):
        genqr_rows, genqr_analysis_rows = [], []
        fusion_rows, fusion_analysis_rows = [], []
        for i, row in topics_df.iterrows():
            qid = str(row["qid"])
            query = str(row["query"])
            if i % 5 == 0:
                print(f"{out_prefix} GenQR processing {i}/{len(topics_df)} qid={qid}")
            keyword_sets, raw_outputs = self.generate_all_keyword_sets(query, n_keywords_per_instruction=6)

            all_keywords = []
            for keywords in keyword_sets:
                all_keywords.extend(keywords)
            all_keywords = genqr_deduplicate_keywords(all_keywords, query, max_keywords=40)
            expanded_query = genqr_build_expanded_query(query, all_keywords, max_terms=36)
            genqr_run = self.retriever.safe_search(expanded_query, fallback_query=query).copy()
            genqr_run["qid"] = qid
            genqr_rows.append(genqr_run[["qid", "docno", "score", "rank"]])
            genqr_analysis_rows.append({
                "qid": qid,
                "query": query,
                "expanded_query": expanded_query,
                "num_keywords": len(all_keywords),
                "keywords": json.dumps(all_keywords, ensure_ascii=False),
                "raw_outputs": json.dumps(raw_outputs, ensure_ascii=False),
            })

            candidate_queries = []
            seen = set()
            original_safe = terrier_safe_query(query)
            candidate_queries.append(original_safe)
            seen.add(original_safe.lower())
            for keywords in keyword_sets:
                keywords = genqr_deduplicate_keywords(keywords, query, max_keywords=8)
                if not keywords:
                    continue
                expanded = genqr_build_expanded_query(query, keywords, max_terms=24)
                key = expanded.lower().strip()
                if key and key not in seen:
                    seen.add(key)
                    candidate_queries.append(expanded)
            runs = []
            for candidate_query in candidate_queries:
                run = self.retriever.safe_search(candidate_query, fallback_query=query).copy()
                run["qid"] = qid
                runs.append(run[["qid", "docno", "score", "rank"]])
            fusion_run = genqr_rrf_fuse(runs, qid=qid, rrf_k=40, max_docs=1000)
            fusion_rows.append(fusion_run)
            fusion_analysis_rows.append({
                "qid": qid,
                "query": query,
                "num_candidate_queries": len(candidate_queries),
                "candidate_queries": json.dumps(candidate_queries, ensure_ascii=False),
                "raw_outputs": json.dumps(raw_outputs, ensure_ascii=False),
            })
        return (
            pd.concat(genqr_rows, ignore_index=True),
            pd.DataFrame(genqr_analysis_rows),
            pd.concat(fusion_rows, ignore_index=True),
            pd.DataFrame(fusion_analysis_rows),
        )
