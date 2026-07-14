"""Command-line entry point for running Prompta experiments.

Example:
    python -m prompta.core.prompta --dataset dl2019 --output_dir outputs/dl2019
"""

import argparse
from pathlib import Path

import pandas as pd
from ir_measures import AP, nDCG, R

from prompta.config import DATASETS, MODEL_NAME
from prompta.text import assert_no_fewshot_overlap
from prompta.llm import LLMGenerator
from prompta.retrieval import Retriever
from prompta.pipeline import PromptaPipeline
from prompta.evaluate import (
    load_topics_qrels,
    run_topics_bm25,
    evaluate_runs,
    paired_metric_compare,
)
from baselines.genqr import GenQREnsembleGenerator


def parse_args():
    parser = argparse.ArgumentParser(description="Run Prompta BM25 reformulation experiments.")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()) + ["all"], default="dl2019")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--model", default=MODEL_NAME)
    return parser.parse_args()


def run_one(dataset_name: str, dataset_id: str, output_dir: Path, model_name: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 90)
    print(f"Running {dataset_name}: {dataset_id}")
    print("=" * 90)

    topics, qrels = load_topics_qrels(dataset_id)
    assert_no_fewshot_overlap(topics, dataset_name=dataset_name)

    retriever = Retriever()
    llm = LLMGenerator(model_name=model_name)

    bm25_run = run_topics_bm25(topics, retriever, label=f"BM25-{dataset_name}")

    genqr = GenQREnsembleGenerator(retriever=retriever, llm=llm)
    genqr_run, genqr_analysis, genqrfusion_rrf_run, genqrfusion_analysis = genqr.run_topics(
        topics, out_prefix=dataset_name
    )

    prompta = PromptaPipeline(retriever=retriever, llm=llm)
    prompta_ensemble_run, prompta_rrf_run, prompta_weighted_run, prompta_analysis = prompta.run_topics(
        topics, out_prefix=dataset_name
    )

    names = [
        "BM25",
        "GenQREnsemble",
        "Prompta-Ensemble",
        "GenQRFusion-RRF",
        "Prompta-RRF",
        "Prompta-Weighted-Score",
    ]
    runs = [
        bm25_run,
        genqr_run,
        prompta_ensemble_run,
        genqrfusion_rrf_run,
        prompta_rrf_run,
        prompta_weighted_run,
    ]
    metrics = evaluate_runs(runs, names, topics, qrels)
    print(metrics)

    metrics.to_csv(output_dir / f"{dataset_name}_metrics.csv", index=False)
    bm25_run.to_csv(output_dir / f"{dataset_name}_bm25_run.tsv", sep="\t", index=False)
    genqr_run.to_csv(output_dir / f"{dataset_name}_genqrensemble_run.tsv", sep="\t", index=False)
    genqrfusion_rrf_run.to_csv(output_dir / f"{dataset_name}_genqrfusion_rrf_run.tsv", sep="\t", index=False)
    prompta_ensemble_run.to_csv(output_dir / f"{dataset_name}_prompta_ensemble_run.tsv", sep="\t", index=False)
    prompta_rrf_run.to_csv(output_dir / f"{dataset_name}_prompta_rrf_run.tsv", sep="\t", index=False)
    prompta_weighted_run.to_csv(output_dir / f"{dataset_name}_prompta_weighted_score_run.tsv", sep="\t", index=False)

    genqr_analysis.to_csv(output_dir / f"{dataset_name}_genqrensemble_analysis.csv", index=False)
    genqrfusion_analysis.to_csv(output_dir / f"{dataset_name}_genqrfusion_rrf_analysis.csv", index=False)
    prompta_analysis.to_csv(output_dir / f"{dataset_name}_prompta_analysis.csv", index=False)

    comparisons = [
        (genqr_run, prompta_ensemble_run, "GenQREnsemble", "Prompta-Ensemble", nDCG @ 10, "genqrensemble_vs_prompta_ensemble_ndcg10"),
        (genqrfusion_rrf_run, prompta_rrf_run, "GenQRFusion-RRF", "Prompta-RRF", nDCG @ 10, "genqrfusion_rrf_vs_prompta_rrf_ndcg10"),
        (genqrfusion_rrf_run, prompta_weighted_run, "GenQRFusion-RRF", "Prompta-Weighted-Score", nDCG @ 10, "genqrfusion_rrf_vs_prompta_weighted_ndcg10"),
        (genqrfusion_rrf_run, prompta_weighted_run, "GenQRFusion-RRF", "Prompta-Weighted-Score", AP @ 1000, "genqrfusion_rrf_vs_prompta_weighted_map1000"),
        (genqrfusion_rrf_run, prompta_weighted_run, "GenQRFusion-RRF", "Prompta-Weighted-Score", R @ 1000, "genqrfusion_rrf_vs_prompta_weighted_recall1000"),
    ]
    summaries = []
    for run_a, run_b, name_a, name_b, metric, filename in comparisons:
        perq, summary = paired_metric_compare(run_a, run_b, name_a, name_b, topics, qrels, metric=metric)
        perq.to_csv(output_dir / f"{dataset_name}_{filename}.csv", index=False)
        summary["comparison_file"] = f"{dataset_name}_{filename}.csv"
        summaries.append(summary)
    pd.DataFrame(summaries).to_csv(output_dir / f"{dataset_name}_significance_summary.csv", index=False)
    print(f"Saved outputs to {output_dir}")


def main():
    args = parse_args()
    selected = DATASETS.keys() if args.dataset == "all" else [args.dataset]
    base_output = Path(args.output_dir)
    for dataset_name in selected:
        run_one(dataset_name, DATASETS[dataset_name], base_output / dataset_name, args.model)


if __name__ == "__main__":
    main()
