# Modeling and Simulation of PCA for Semantic Vector Representation Optimization Using Python and MATLAB

## Project Overview

This TAPMS research project compares covariance eigendecomposition and economy SVD for principal component analysis (PCA) on CPU. It evaluates numerical behavior on synthetic matrices and the storage, ranking quality, latency, and preprocessing trade-offs of PCA for dense retrieval on SciFact.

## Research Objectives

- Compare execution time and memory across matrix sizes, shapes, precisions, and thread limits.
- Validate numerical agreement and investigate small eigenvalues under ill-conditioning.
- Measure how dimensionality reduction affects cosine retrieval and when it recovers its preprocessing cost.
- Recheck the historical latency difference between original vectors and full-dimensional PCA under a controlled protocol.

## PCA Implementations

| Runtime | EIG | SVD |
|---|---|---|
| Python | NumPy `eigh` on the centered covariance matrix | NumPy `svd(full_matrices=False)` on the centered data |
| MATLAB | `eig` on the symmetric centered covariance matrix | `svd(Xc,'econ')` on the centered data |

The four implementations use observations as rows, sample covariance normalization by N−1, and descending principal directions. EIG forms a feature-by-feature Gram matrix. SVD works directly on the centered data and recovers covariance eigenvalues from squared singular values. scikit-learn PCA and MATLAB Statistics and Machine Learning Toolbox PCA serve as references. [Mathematical background](docs/mathematical_background.md) · [MATLAB interface](matlab/README.md)

## Experimental Methodology

| Experiment | Scope |
|---|---|
| E1 | Analytical and numerical correctness |
| E2–E3 | Scaling with observations and features, including tall and wide matrices |
| E4–E5 | Float32 versus Float64, conditioning, numerical rank, and spectral stability |
| E6 | Explained variance and reconstruction over a grid of retained dimensions |
| E7–E8 | SciFact retrieval quality, storage, latency, and break-even query count |
| E9 | Speedup and efficiency under different thread ceilings |
| E7-S | Controlled retrieval latency, execution order, memory layout, stage timing, and amortization |

The comparison shares seeded inputs and checksums. The Full numerical profile uses three warm-ups and twenty measured repetitions. E7-S uses three independent rounds, fresh Python and MATLAB processes, one computational thread, three warm-ups, five repetitions, counterbalanced representation order, and the same test queries. The tested host used an Intel Core Ultra 7 258V, 32 GiB RAM, Windows 11 Pro, Python 3.12.10, and MATLAB R2026a Update 5. [Full report and platform](docs/final_experimental_report.md) · [Benchmark protocol](docs/benchmarking_protocol.md)

## Dataset and Semantic Embeddings

SciFact uses the BEIR train/test splits and Float32 vectors from `sentence-transformers/all-MiniLM-L6-v2`. The corpus, query order, text preprocessing, model revision, and checksums are recorded in the manifests. K is selected on train and evaluated on test. B1 uses the original embeddings, B2 centers them, and B3 rotates the centered vectors with full-dimensional PCA. Reduced models retain K components. [Embedding provenance](results/20261205-225027-semantic-both-ac2378/metadata/embeddings.json)

## Evaluation Metrics

Numerical metrics include explained variance, relative reconstruction error, spectral error, orthogonality, and projector agreement. Performance metrics include fit, transform, inverse transform, combined fit + transform, RSS, median latency, IQR, and throughput. Retrieval metrics include nDCG@10, Recall@10, MRR@10, overlap, and cosine distortion. Break-even divides incremental preprocessing cost by the mean per-query time saving and rounds up under the protocol's finite-threshold rules. [Experimental protocol](docs/experimental_protocol.md)

## Main Experimental Results

**Numerical performance.** Across the 63 E2–E6 configurations, the lowest median fit + transform time was recorded for Python EIG in 30, MATLAB EIG in 30, MATLAB SVD in 3, and Python SVD in 0. IQR overlap and ties are reported in the source. These counts describe the tested grid. SVD avoids squaring the condition number through the Gram matrix and was more reliable for the small eigenvalues in the reported ill-conditioned Float32 examples. The magnitude of the error varies by configuration. [Case winners](results/final_execution/tables/case_winners.csv) · [Stability reference](results/20261205-225415-full-both-78427d/tables/stability_reference.csv)

**SciFact.** Reducing 384 dimensions to 128 retained test nDCG@10 of 0.63403 versus 0.64508 for B1, a 1.71% relative decrease. Corpus storage with the PCA model dropped by 64.18%. These figures use Python EIG, test, individual search. [Semantic aggregates](results/20261205-225027-semantic-both-ac2378/processed/semantic.csv)

**Controlled latency.** E7-S did not reproduce the large B3 advantage over B1 observed in the initial E7 timing. Test top-10 rankings for B2 and B3 were identical under the controlled protocol. The following entries are E7-S pooled medians in ms/query. [Latency CSV](results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv) · [Semantic validation](results/20261206-144929-semantic-latency-fadf4c/processed/semantic_validation.csv)

| Representation | Python individual | MATLAB individual | Python batch | MATLAB batch |
|---|---:|---:|---:|---:|
| B1 | 1.0668 | 0.8384 | 0.7848 | 0.7150 |
| B2 | 1.0651 | 0.8407 | 0.7827 | 0.7107 |
| B3 EIG | 1.1123 | 0.8982 | 0.7947 | 0.7264 |
| B3 SVD | 1.1195 | 0.9080 | 0.7912 | 0.7206 |
| PCA128 EIG | 0.8099 | 0.6432 | 0.6723 | 0.6188 |
| PCA128 SVD | 0.8207 | 0.6487 | 0.6770 | 0.6183 |

**Amortization.** Ranges are queries across the three E7-S rounds using the E8 mean-latency convention. [Break-even comparisons](results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv)

| Runtime and solver | Individual | Batch |
|---|---:|---:|
| Python EIG | 187–265 | 529–611 |
| Python SVD | 1,182–2,012 | 3,755–5,462 |
| MATLAB EIG | 235–273 | 503–743 |
| MATLAB SVD | 875–1,054 | 2,049–3,489 |

**Parallelism.** For the E9 matrix (16,000 × 512, K=128, Float64), the speedups at the eight-thread ceiling relative to one thread were Python EIG 1.30×, Python SVD 0.94×, MATLAB EIG 2.06×, MATLAB SVD 1.35×. [Speedup and efficiency](results/20261205-234916-full-both-a1b1ec/tables/thread_speedups.csv)

![Tall/wide behavior for E3 wide matrices](figures/20261205-225415-full-both-78427d/E3_wide.png)

![Controlled median retrieval latency from E7-S](results/20261206-144929-semantic-latency-fadf4c/figures/latency.png)

## Repository Structure

| Path | Contents |
|---|---|
| `python/`, `matlab/`, `main.py` | PCA, common evaluation, experiment orchestration, workers and CLI |
| `configs/` | Experiment profiles and reproducibility settings |
| `tests/`, `matlab/tests/` | Unit tests |
| `results/` | Validated results, methodological supplements and identified historical comparison tables |
| `figures/`, `results/*/figures/` | Original PNG and PDF figures |
| `docs/` | Methods, reports, bibliography and provenance |

[Article guide and source columns](ARTICLE_GUIDE.md) · [Figure provenance](docs/figure_provenance.md)

## Installation and Requirements

Use Python 3.12 and create a virtual environment. For comparative runs, install MATLAB and make its executable available on PATH or pass `--matlab`. The MATLAB PCA reference requires Statistics and Machine Learning Toolbox.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install "torch==2.7.1+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-semantic.txt
```

The last two commands are for SciFact embedding generation. Raw SciFact files, model weights, binary embeddings and worker exchange files are generated or downloaded locally.

## Reproducing the Experiments

Run commands from the repository root. Start with Quick before running Full. New runs write to their own run IDs. Use the same software versions and thread settings for comparisons.

```powershell
python main.py validate --environment both
python main.py benchmark --environment both --profile quick
python main.py benchmark --environment both --profile full
python main.py benchmark --environment both --profile full --experiment E9
python main.py prepare-data
python main.py generate-embeddings
python main.py semantic --environment both
python main.py supplement fresh-rss
python main.py supplement timing-rounds
python main.py supplement controlled-precision
python main.py supplement semantic-latency --pilot
python main.py supplement semantic-latency
```

E7-S verifies data hashes against the archived E7 manifest and requires the verified embeddings cache. The pilot estimates runtime before the full study. Recomputed timings will vary with the hardware and operating environment. [Experiment guide](docs/experiment_guide.md)

## Running the Tests

```powershell
python -m pytest -q
matlab -batch "addpath('matlab','matlab/algorithms'); r=runtests('matlab/tests'); assert(all([r.Passed]));"
```

## Reproducing the Figures

`python main.py plots --run RUN_ID` builds standard comparative figures from the selected run. The supplementary plots are implemented in `results/final_execution/build_report.py` and `python/experiments/semantic_latency_report.py`. The historical combined report script expects the original run artifacts, including some intermediate files omitted from this public snapshot. The included figures are the original files. [Per-figure inputs and scripts](docs/figure_provenance.md)

## Limitations

The timings characterize one CPU platform, its software stack, and the tested configurations. SciFact represents one retrieval corpus. The E7-S independent sample consists of three rounds. Cache, clock scaling, and internal BLAS behavior were not directly instrumented. The exact mechanism behind the historical E7 B1/B3 discrepancy remains unidentified. [Limitations and validation history](docs/publication_scope.md)

## Citation

Use [CITATION.cff](CITATION.cff) for citation metadata and identify the snapshot version in your bibliography.

## References

See the [project bibliography](docs/bibliography.md) for PCA, numerical stability, SciFact, BEIR, sentence embeddings, and software references.
