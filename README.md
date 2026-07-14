# Prompta: LLM Query Reformulation for Ensemble-Based Sparse Retrieval

This repository contains the implementation of **Prompta**, an intent-guided and drift-aware LLM query reformulation framework for BM25-based sparse retrieval.

## Repository structure

```text
prompta-tpdl2026/
├── baselines/                  # Baseline reformulation methods used in the paper
│   └── genqr/                  # GenQREnsemble and GenQRFusion-RRF reimplementation
├── data/                       # Dataset notes; benchmark data are loaded via ir_datasets/PyTerrier
├── prompta/                    # Prompta implementation
│   ├── core/                   # Command-line entry point
│   │   └── prompta.py
│   ├── config.py               # Constants, dataset names, and few-shot examples
│   ├── evaluate.py             # Metrics and statistical tests
│   ├── fusion.py               # Append, RRF, and weighted-score fusion
│   ├── generation.py           # Candidate generation
│   ├── llm.py                  # Qwen2.5-7B-Instruct wrapper
│   ├── patterns.json           # Query-intent categories and reformulation instructions
│   ├── pipeline.py             # End-to-end Prompta pipeline
│   ├── prompts.json            # LLM prompt templates
│   ├── retrieval.py            # PyTerrier/Terrier BM25 retrieval backend
│   ├── text.py                 # Tokenization, stopwords, and overlap checks
│   └── validation.py           # Candidate validation and weighting
├── requirements.txt
└── README.md
```

The repository intentionally does **not** include large generated result files or the MS MARCO passage collection. Output files are written to a user-specified local directory, for example `outputs/`, which should normally remain untracked.

## Installation

```bash
pip install -r requirements.txt
```

The experiments require PyTerrier, ir_datasets, and access to the MS MARCO Passage index through PyTerrier/Terrier. LLM-based methods require a GPU-capable environment for `Qwen/Qwen2.5-7B-Instruct`.

## Running experiments

Run one dataset:

```bash
python -m prompta.core.prompta --dataset dl2019 --output_dir outputs
```

Run all configured datasets:

```bash
python -m prompta.core.prompta --dataset all --output_dir outputs
```

The command writes run files, metrics, per-query comparisons, and analysis CSV files into the selected output directory.

## Few-shot overlap guard

The implementation checks whether any few-shot example defined in prompta/config.py exactly matches an evaluation topic after lowercasing and removing surrounding whitespace. If an overlap is detected, the experiment stops before initializing or running the LLM.


