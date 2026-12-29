# INKER++ — Faithful Reproduction and Research Improvement

Reproducible implementation of **"INKER: Adaptive Dynamic Retrieval-Augmented Generation with Internal-External Knowledge Integration"** (Mingjun Zhou et al., *Information Processing & Management*, 63 (2026), 104534), followed by controlled research improvements under the name **INKER++**.

## Project Overview

This repository is organized into two clearly separated tracks to preserve research integrity:

1. **Faithful Original INKER (`E1`)**: Reproduces the paper's architecture as closely as available artifacts and compute permit:
   - **IE-KRT** (Internal-External Knowledge based Retrieval Trigger): Query complexity evaluator (`Eva`, T5-large backbone), hidden-state PCA-based token confidence detector, semantic contribution indicator, and thresholded trigger $K(t_i) = (E - \tilde{m}_i) \cdot s_i > \theta$.
   - **IE-KQF** (Internal-External Knowledge based Query Formulator): Attention-based internal phrase extraction ($P$) concatenated with LLM-extracted external query context ($I$), $q^+ = \text{concat}(P, I)$.
   - **Continual Generation**: Truncate-and-continue dynamic RAG loop with Elasticsearch BM25 over English Wikipedia (top-$k = 3$).
2. **INKER++ (`E2`–`E6`)**: Modular, independently configurable improvements evaluated against both a standard RAG baseline (`E0`) and faithful original INKER (`E1`):
   - Multi-signal calibrated confidence estimation
   - Adaptive retrieval threshold
   - Hybrid retrieval (BM25 + dense + RRF + optional reranking)
   - Multi-hop reasoning state tracking
   - Evidence verification

## Development & Execution Workflow

- **Local Machine (Windows 11)**: Source code editing (`src/inker/`), notebook authoring (`notebooks/`), configuration (`configs/`), unit tests (`tests/`), and version control.
- **Google Colab (via VS Code / IDE Colab Extension)**: All GPU workloads, model downloads/inference, lightweight component training, and benchmark runs.
- **Persistent Storage**: Configurable local or Google Drive paths for datasets, checkpoints, and resumable experiment logs.

## Repository Structure

- `configs/` — YAML configurations for original INKER, INKER++, and experiment matrices.
- `docs/` — Paper analysis, architecture design, implementation notes, experiment protocol, and reference PDF ([1-s2.0-S0306457325004753-main.pdf](docs/references/1-s2.0-S0306457325004753-main.pdf)).
- `notebooks/` — Ordered Colab-ready notebooks (`00` through `06`) that import reusable logic from `src/inker/`.
- `src/inker/` — Modular Python package (`models`, `retrieval`, `controller`, `formulation`, `reasoning`, `pipeline`, `evaluation`).
- `tests/` — Unit tests for core components (CPU-safe).
- `scripts/` — Helper utilities for data preparation and experiment management.
- `data/` — Local dataset cache metadata (raw datasets are git-ignored).
- `results/` — Experiment result artifacts and summaries (large outputs are git-ignored).

## Current Status

- **Full Paper-Fidelity Remediation & Track A + Track B Complete**:
  - Faithful Original INKER (`E1`), `wo-RAG`, Standard RAG (`E0`), `DRAGIN` baseline (Tables 2/4/6), Paper Tables C.4/C.5 ablations (`P-only`, `I-only`, `In-only`), and INKER++ (`E2`–`E6`) implemented in `src/inker/`.
  - **31/31 CPU-only unit tests passing** (including crash-resumable `Eva` training & chunked PCA extraction checkpoints, RepE paired-difference PCA, Table C.7 `calibrated_sigmoid`, digit-safe subword stop-words, 95% CIs, and dual EM/F1 paired $t$-tests).
  - Pre-remediation `HotpotQA eval_500` ($n = 500$) results and root-cause audit documented in [docs/research_report.md](docs/research_report.md); notebooks `02`–`06` are ready for post-remediation `eval_500` runs on Google Colab A100 (`HotpotQA` & `2WikiMultihopQA`).
