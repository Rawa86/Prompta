"""BM25 retrieval and MS MARCO passage helpers."""

import re
import time
import pandas as pd
import numpy as np
import pyterrier as pt
import ir_datasets
from .config import BM25_DATASET, BM25_INDEX, BM25_NUM_RESULTS
from .text import important_terms, terrier_safe_query


def start_pyterrier():
    try:
        started = pt.java.started()
    except Exception:
        try:
            started = pt.started()
        except Exception:
            started = False
    if not started:
        pt.java.init()


def load_bm25(max_retries: int = 4, wait_sec: int = 15):
    start_pyterrier()
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            print(f"Loading BM25 attempt {attempt}/{max_retries}...")
            return pt.BatchRetrieve.from_dataset(
                BM25_DATASET,
                BM25_INDEX,
                wmodel="BM25",
                num_results=BM25_NUM_RESULTS,
            )
        except Exception as err:
            last_err = err
            if attempt < max_retries:
                time.sleep(wait_sec)
    raise last_err


def ensure_rank(run: pd.DataFrame) -> pd.DataFrame:
    run = run.copy()
    if "rank" not in run.columns:
        run = run.sort_values("score", ascending=False).reset_index(drop=True)
        run["rank"] = np.arange(len(run))
    return run


class Retriever:
    def __init__(self, bm25=None, docstore=None):
        self.bm25 = bm25 if bm25 is not None else load_bm25()
        self.docstore = docstore if docstore is not None else ir_datasets.load("msmarco-passage").docs_store()

    def safe_search(self, query_text: str, fallback_query: str | None = None) -> pd.DataFrame:
        if fallback_query is None:
            fallback_query = query_text
        for q in [terrier_safe_query(query_text), terrier_safe_query(fallback_query), terrier_safe_query(" ".join(important_terms(fallback_query)))]:
            try:
                run = self.bm25.search(q)
                if run is not None and len(run) > 0:
                    return ensure_rank(run)
            except Exception:
                continue
        return ensure_rank(self.bm25.search(terrier_safe_query(fallback_query)))

    def fetch_doc_text(self, docno: str, max_chars: int = 500) -> str:
        try:
            doc = self.docstore.get(str(docno))
            text = getattr(doc, "text", "")
            text = re.sub(r"\s+", " ", str(text)).strip()
            return text[:max_chars]
        except Exception:
            return ""

    def top_docs(self, query: str, top_k: int = 5, max_chars_per_doc: int = 500):
        run = self.safe_search(query, fallback_query=query)
        docs = []
        for _, row in run.head(top_k).iterrows():
            docno = str(row["docno"])
            docs.append({
                "docno": docno,
                "score": float(row["score"]),
                "text": self.fetch_doc_text(docno, max_chars=max_chars_per_doc),
            })
        return docs, run


def format_docs_for_prompt(docs, max_docs: int = 3) -> str:
    chunks = []
    for i, doc in enumerate(docs[:max_docs], 1):
        chunks.append(f"[Doc {i}] score={doc['score']:.4f}\n{doc['text']}")
    return "\n\n".join(chunks)
