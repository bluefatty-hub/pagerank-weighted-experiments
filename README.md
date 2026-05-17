# PageRank Reproduction and Weighted Improvement Experiments

This repository contains the Python scripts used in the experiment report
`PageRank算法复现及加权改进实验报告`.

The experiment first reproduces the standard PageRank model, then compares three
weighted variants:

- in-degree weighted PageRank
- TF-IDF cosine similarity weighted PageRank
- hybrid weighted PageRank combining in-degree and semantic similarity

It also includes a parameter sensitivity experiment for `gamma` and `eta`.

## Files

| File | Description |
| --- | --- |
| `pagerank_book_reproduction.py` | Reproduces the standard PageRank model, including adjacency matrix construction, dangling-node correction, Google matrix construction, power iteration, direct solving, and visualizations. |
| `pagerank_weight_comparison.py` | Compares equal-weight PageRank with in-degree weighted PageRank. |
| `pagerank_similarity_comparison.py` | Compares equal-weight PageRank with TF-IDF cosine similarity weighted PageRank. |
| `pagerank_hybrid_comparison.py` | Compares equal-weight, in-degree weighted, similarity weighted, and hybrid weighted PageRank. |
| `pagerank_parameter_sensitivity.py` | Scans different values of `gamma` and `eta` to analyze parameter sensitivity. |

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

The scripts were written for Python 3.13, but they should also work with recent
Python 3 versions.

## How to Run

Run the scripts in the following order:

```bash
python pagerank_book_reproduction.py
python pagerank_weight_comparison.py
python pagerank_similarity_comparison.py
python pagerank_hybrid_comparison.py
python pagerank_parameter_sensitivity.py
```

Each script creates its own output folder containing CSV files, figures, and a
short Markdown summary.

## Notes

The webpage network and webpage descriptions are manually constructed for a
small-scale, interpretable experiment. Therefore, the results are intended as a
conceptual verification of PageRank weighting strategies rather than a final
ranking conclusion for the real Web.
