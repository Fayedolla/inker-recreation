# Experiment Protocol — INKER vs. INKER++

## Research Question

**Can INKER++ improve answer quality while reducing unnecessary retrieval operations, latency, and computational cost compared with original INKER?**

## Controlled Experimental Matrix

| ID | Configuration | Description |
|---|---|---|
| `E0` | Standard RAG baseline (`SR-RAG`) | One-shot BM25 retrieval (`top_k=3`) prepended to the prompt |
| `E1` | Faithful Original INKER | Original `IE-KRT` ($K(t_i)=(E-\tilde{m}_i)\cdot s_i > \theta$) + `IE-KQF` ($q^+=\text{concat}(P, I)$) + BM25 continual generation |
| `E2` | INKER + Improved Confidence | `E1` + calibrated multi-signal confidence ($C_i = \alpha C_{\text{hidden}} + \beta C_{\text{prob}} + \gamma C_{\text{consistency}}$) |
| `E3` | `E2` + Adaptive Threshold | `E2` + dynamic threshold $\theta_i$ conditioned on complexity, uncertainty, and retrieval cost |
| `E4` | `E3` + Hybrid Retrieval | `E3` + BM25 + dense vector retrieval with RRF (+ optional cross-encoder reranking) |
| `E5` | `E4` + Multi-hop Reasoning State | `E4` + explicit reasoning state tracking for query formulation |
| `E6` | `E5` + Evidence Verification | Full INKER++ stack with support, relevance, and conflict verification |

Independent ablations will also test each improvement in isolation against `E1`, plus sensitivity sweeps over $\theta$ (mirroring Table 5 of the paper).

## Datasets & Reproducible Sampling

- **Benchmarks**: `2WikiMultihopQA`, `HotpotQA`, `Natural Questions (NQ)`, `StrategyQA`.
- **Full Eval Subsets**: 500 randomly sampled test/validation examples per dataset using fixed `random_seed = 42` (matching Table A.1 size; exact sample ID manifests saved to `data/`).
- **Smoke-Test Subsets**: 10 examples per dataset for rapid Colab validation.
- **Prompts**: Dataset-specific few-shot prompts from Appendix D (Figs. D.2–D.5, 6 in-context examples per Table A.1) and Fig. 3 / Fig. D.6 for external knowledge extraction.

## Metrics & Statistical Testing

- **Paper Metrics**:
  - `2WikiMultihopQA`, `HotpotQA`, `NQ`: Exact Match (`EM`), Token-level `F1`.
  - `StrategyQA`: `Accuracy` (ground-truth inclusion / yes-no match).
  - Retrieval Efficiency: Average retrieval calls per question, retrieval frequency (No / Single-step / Multi-step breakdown, matching Table 3).
  - Token Consumption: Average generated/consumed tokens (matching Fig. 5).
- **Additional Engineering Metrics**:
  - End-to-end latency per question (seconds).
  - Peak GPU VRAM usage and runtime hardware telemetry.
- **Significance**: Paired $t$-tests ($p < .05$) on identical 500-example subsets (matching Appendix A).

## Mandatory Per-Run Logged Artifacts

Every run persists JSONL per-example checkpoints (for Colab disconnect recovery) and a summary JSON containing:
- Resolved YAML config + `random_seed`
- Model identifier + precision/quantization mode
- Dataset name + sample IDs
- Per-example predictions, ground-truth answers, $E$, trigger positions, $P$, $I$, $q^+$, retrieved docs, retrieval count
- Aggregated `EM`, `F1`, `Accuracy`, retrieval stats, latency, token counts
- Colab hardware info (GPU model, VRAM, PyTorch/CUDA version) and UTC timestamp
