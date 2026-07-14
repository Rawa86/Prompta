"""End-to-end Prompta pipeline."""

import json
import pandas as pd
from .generation import generate_all_candidates
from .validation import collect_scored_candidates
from .fusion import build_prompta_append_query, prompta_rrf_fuse, prompta_weighted_score_fuse


class PromptaPipeline:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm

    def process_query(self, qid: str, query: str):
        docs, _ = self.retriever.top_docs(query, top_k=5, max_chars_per_doc=500)
        pattern, candidates, keyword_sets = generate_all_candidates(query, docs, self.llm)
        scored = collect_scored_candidates(query, candidates, docs, self.retriever)

        append_query = build_prompta_append_query(query, scored, max_extra_terms=24, max_total_terms=40)
        append_run = self.retriever.safe_search(append_query, fallback_query=query).copy()
        append_run["qid"] = str(qid)

        rrf_run = prompta_rrf_fuse(scored, qid=str(qid), max_docs=1000)
        weighted_run = prompta_weighted_score_fuse(scored, qid=str(qid), max_docs=1000)

        analysis = {
            "qid": str(qid),
            "query": query,
            "selected_category": pattern["category"],
            "prompta_append_query": append_query,
            "num_raw_candidates": len(candidates),
            "num_selected_candidates": len(scored),
            "selected_candidates": json.dumps([
                {
                    "candidate": row["candidate"],
                    "selector_score": row["selector_score"],
                    "weight": row["fusion_weight"],
                    "anchor": row["anchor_ratio"],
                    "drift": row["drift_penalty"],
                    "context": row["context_alignment"],
                    "overlap": row["overlap_with_original"],
                    "is_original": row["is_original"],
                }
                for row in scored
            ], ensure_ascii=False),
            "keyword_sets": json.dumps(keyword_sets, ensure_ascii=False),
            "top_doc_1": docs[0]["text"] if len(docs) > 0 else "",
            "top_doc_2": docs[1]["text"] if len(docs) > 1 else "",
            "top_doc_3": docs[2]["text"] if len(docs) > 2 else "",
        }
        return append_run[["qid", "docno", "score", "rank"]], rrf_run, weighted_run, analysis

    def run_topics(self, topics_df: pd.DataFrame, out_prefix: str = "dataset"):
        ensemble_rows, rrf_rows, weighted_rows, analysis_rows = [], [], [], []
        for i, row in topics_df.iterrows():
            qid = str(row["qid"])
            query = str(row["query"])
            if i % 5 == 0:
                print(f"{out_prefix} Prompta processing {i}/{len(topics_df)} qid={qid}")
            ensemble_run, rrf_run, weighted_run, analysis = self.process_query(qid, query)
            ensemble_rows.append(ensemble_run)
            rrf_rows.append(rrf_run)
            weighted_rows.append(weighted_run)
            analysis_rows.append(analysis)
        return (
            pd.concat(ensemble_rows, ignore_index=True),
            pd.concat(rrf_rows, ignore_index=True),
            pd.concat(weighted_rows, ignore_index=True),
            pd.DataFrame(analysis_rows),
        )
