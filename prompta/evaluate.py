"""Dataset loading and evaluation helpers."""

import numpy as np
import pandas as pd
import pyterrier as pt
from scipy.stats import ttest_rel
from ir_measures import AP, nDCG, R
from .retrieval import start_pyterrier

EVAL_METRICS = [R @ 1000, nDCG @ 10, AP @ 1000]


def load_topics_qrels(dataset_id: str):
    start_pyterrier()
    dataset = pt.get_dataset("irds:" + dataset_id)
    topics = dataset.get_topics()
    qrels = dataset.get_qrels()
    topics["qid"] = topics["qid"].astype(str)
    topics["query"] = topics["query"].astype(str)
    qrels["qid"] = qrels["qid"].astype(str)
    qrels["docno"] = qrels["docno"].astype(str)
    return topics, qrels


def clean_metric_names(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "AP@1000": "mAP@1000",
        "AP(rel=2)@1000": "mAP@1000",
        "R@1000": "Recall@1000",
        "R(rel=2)@1000": "Recall@1000",
        "nDCG@10": "nDCG@10",
        "nDCG(rel=2)@10": "nDCG@10",
    }
    return df.rename(columns={column: rename_map.get(str(column), str(column)) for column in df.columns})


def run_topics_bm25(topics_df, retriever, label="BM25"):
    rows = []
    for i, row in topics_df.iterrows():
        qid = str(row["qid"])
        query = str(row["query"])
        run = retriever.safe_search(query, fallback_query=query)
        run["qid"] = qid
        rows.append(run[["qid", "docno", "score", "rank"]])
        if (i + 1) % 10 == 0:
            print(f"{label}: processed {i+1}/{len(topics_df)}")
    return pd.concat(rows, ignore_index=True)


def evaluate_runs(runs, names, topics, qrels):
    exp = pt.Experiment(runs, topics=topics, qrels=qrels, eval_metrics=EVAL_METRICS, names=names, round=4)
    return clean_metric_names(exp)


def paired_metric_compare(run_a, run_b, name_a, name_b, topics, qrels, metric=nDCG @ 10):
    perq = pt.Experiment([run_a, run_b], topics=topics, qrels=qrels, eval_metrics=[metric], names=[name_a, name_b], perquery=True, round=6)
    if {"name", "qid", "value"}.issubset(set(perq.columns)):
        a = perq[perq["name"] == name_a][["qid", "value"]].rename(columns={"value": name_a})
        b = perq[perq["name"] == name_b][["qid", "value"]].rename(columns={"value": name_b})
    else:
        if "qid" not in perq.columns:
            perq = perq.reset_index()
        metric_cols = [column for column in perq.columns if "nDCG" in str(column) or "AP" in str(column) or "R@" in str(column)]
        metric_col = metric_cols[0]
        a = perq[perq["name"] == name_a][["qid", metric_col]].rename(columns={metric_col: name_a})
        b = perq[perq["name"] == name_b][["qid", metric_col]].rename(columns={metric_col: name_b})
    out = a.merge(b, on="qid", how="inner")
    out["delta"] = out[name_b] - out[name_a]
    try:
        _, p_value = ttest_rel(out[name_b], out[name_a])
    except Exception:
        p_value = np.nan
    summary = {
        "baseline": name_a,
        "method": name_b,
        "baseline_mean": float(out[name_a].mean()),
        "method_mean": float(out[name_b].mean()),
        "delta_mean": float(out["delta"].mean()),
        "p_value": float(p_value) if p_value == p_value else np.nan,
        "wins": int((out["delta"] > 0).sum()),
        "losses": int((out["delta"] < 0).sum()),
        "ties": int((out["delta"] == 0).sum()),
    }
    return out, summary
