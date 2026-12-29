# Research Report — INKER Faithful Reproduction & INKER++ Evaluation

**Reference Paper**: Mingjun Zhou, Jiuyang Tang, Weixin Zeng, Xiang Zhao, *"INKER: Adaptive dynamic retrieval augmented generation with internal-external knowledge integration"*, *Information Processing & Management*, Vol. 63 (2026), 104534 ([PDF](references/1-s2.0-S0306457325004753-main.pdf)).

**Main Research Question**:
> *Can INKER++ improve answer quality while reducing unnecessary retrieval operations, latency, and computational cost compared with original INKER?*

---

## 1. Executive Summary

We completed both a full-scale **`HotpotQA eval_500` ($n = 500$)** benchmark run and an exhaustive 21-page paper-to-code audit on **`mistralai/Mistral-7B-v0.1` (`float16`)** over **4,956 deduplicated real Wikipedia paragraphs** (zero answer leakage) on **NVIDIA A100-SXM4-40GB**:

1. **Pre-Remediation `HotpotQA eval_500` ($n = 500$) Results**:
   - **`wo-RAG`**: `0.220 EM / 0.332 F1 / 0.278 Acc` (`0.00` retrievals, `12.03 s`).
   - **`E0` (Standard RAG, BM25 top-3)**: `0.302 EM / 0.409 F1 / 0.364 Acc` (`1.00` retrieval, `12.16 s`) — closely matching Paper Table 2 `SR-RAG` (`0.280 EM / 0.408 F1`).
   - **`E1` (Original INKER, pre-remediation)**: Collapsed to `0.184 EM / 0.253 F1 / 0.228 Acc` with **`4.64` retrievals/question (`95.0%` multi-step!)** and `10.03 s` latency.
   - **`E6` (Full INKER++, pre-remediation)**: Achieved **`0.262 EM / 0.379 F1 / 0.332 Acc`** (`+7.8 EM / +12.6 F1 / +10.4 Acc` vs. pre-fix `E1`), cutting retrievals by **`-85.3%`** (`0.682` calls, `53.4%` no-retrieval) and running **`3.2×` faster than `E1` (`3.09 s`)** and **`3.9×` faster than `E0` (`12.16 s`)**.
2. **Root-Cause Paper Audit Diagnosis (Now Fixed in Codebase)**:
   - Exhaustive inspection of **Table C.7 (p. 16)**, **Appendix B (p. 14)**, and **Figs. 2–6 & A.1** proved why pre-remediation `E1` collapsed into `95.0%` multi-step over-retrieval:
     1. **Sequence min-max `scale()` violates Table C.7**: Min-max forces the lowest-scoring token in every sequence to `0.0`, making Table C.7's *"All values are greater than 0.5"* mathematically impossible.
     2. **Overfit `t5-large` `Eva` (`loss = 0.0023`)**: Training 15 epochs without a validation split or label smoothing on `10 × 40` duplicated Class-0 sentences saturated HotpotQA complexity at $E \approx 0.999$ (vs. Table C.7's `0.72` / `0.85`).
     3. **Missing RepE paired-difference PCA & prefix truncation** (+ Fig. A.1 Rule 1 violation in Template #19).
     4. **Fig. 4 prefix duplication** (`Context:{prefix}` repeated in `Answer:{answer_prefix}`), plus unfair `Eva` (`03` T5 vs. `04`/`06` Heuristic) and `top_k` (`E1 = 3` vs. `E2`/`E3 = 4`) splits.
3. **Full Remediation & Track B Coverage Ready for Post-Fix `eval_500`**:
   - All fixes are implemented and verified with **31/31 CPU-only unit tests**, including **atomic crash-resumable Drive checkpointing** for both PCA calibration and `t5-large` `Eva` training, unified calibrated `T5 Eva` across `03`/`04`/`06`, `DRAGIN` baseline (Tables 2/4/6), Paper Tables C.4/C.5 ablations (`P-only`, `I-only`, `In-only`), 95% CIs, dual EM + F1 paired $t$-tests, and Paper Fig. 5 & Table 3 plots.

---

## 2. Full-Scale `HotpotQA eval_500` Results ($n = 500$, Pre-Remediation Baseline)

> **Runtime Telemetry**: Google Colab `NVIDIA A100-SXM4-40GB` (`39.49 GB` VRAM), `mistralai/Mistral-7B-v0.1` (`float16`, greedy decoding), `hotpotqa_eval_500_seed42.json` ($n = 500$), 4,956 real Wikipedia paragraphs.
> *Note*: In this pre-remediation run, `E1` used uncalibrated `t5-large` `Eva` + sequence min-max PCA (`4.64` calls), while `E2`–`E6` used `HeuristicComplexityEvaluator` (`top_k = 4`, `max_calls = 2`). Run `05_evaluation.ipynb` (`EVAL_MODE = "eval_500"`) on Drive logs for exact dual EM/F1 $p$-values and 95% CIs, then re-run `02` → `03` → `04` → `05` to populate Section 3 below with strictly fair post-remediation numbers.

| Exp | Configuration | EM | F1 | Accuracy | Avg Retrievals | No / Single / Multi (%) | Avg Latency (s) | Avg Tokens (raw) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `wo-RAG` | Direct Generation (No Retrieval) | 0.220 | 0.332 | 0.278 | 0.000 | `100.0 / 0.0 / 0.0` | 12.03 | 28.80 *(words)* |
| `E0` | Standard RAG (`SR-RAG`, BM25 top-3) | **0.302** | **0.409** | **0.364** | 1.000 | `0.0 / 100.0 / 0.0` | 12.16 | 31.91 *(words)* |
| `E1` *(pre-fix)* | Original INKER (overfit `Eva` + min-max PCA) | 0.184 | 0.253 | 0.228 | 4.638 | `3.6 / 1.4 / 95.0` | 10.03 | 93.09 *(subwords)* |
| `E2` *(pre-fix)* | INKER + Multi-Signal Confidence | 0.214 | 0.333 | 0.278 | **0.362** | `78.2 / 7.4 / 14.4` | 3.84 | 53.61 *(subwords)* |
| `E3` *(pre-fix)* | `E2` + Adaptive Threshold | 0.232 | 0.341 | 0.294 | 0.704 | `53.4 / 22.8 / 23.8` | 4.37 | 60.19 *(subwords)* |
| `E4` *(pre-fix)* | `E3` + Hybrid BM25+BGE + CE Rerank | 0.256 | 0.375 | 0.332 | 0.692 | `53.4 / 24.0 / 22.6` | 3.33 | 62.24 *(subwords)* |
| `E5` *(pre-fix)* | `E4` + Multi-Hop Reasoning State | 0.250 | 0.373 | 0.328 | 0.690 | `53.4 / 24.2 / 22.4` | 3.30 | 61.61 *(subwords)* |
| **`E6`** *(pre-fix)* | **Full INKER++ (+ CE Verifier & Accumulation)** | **0.262** | **0.379** | **0.332** | **0.682** | **`53.4 / 25.0 / 21.6`** | **3.09** | 57.58 *(subwords)* |

---

## 3. Post-Remediation `eval_500` Benchmark (Pending Colab A100 Execution)

After pushing the remediated codebase and running `02_model_setup.ipynb` (resumable RepE PCA + calibrated `t5-large` `Eva`) → `03_original_inker.ipynb` (skips saved `wo-RAG` & `E0`, runs fixed `E1` + `DRAGIN`) → `04_inker_plus.ipynb` (unified `T5 Eva`, `top_k=3` on `E2`–`E3`, unified `max_retrieval_calls=5`) → `05_evaluation.ipynb`, record the strictly fair post-remediation results (`EM ± 95% CI`, `F1 ± 95% CI`, dual EM/F1 $p$-values vs. `E1`, `avg_consumed_tokens`, Fig. 5 density plot, and Table 3 step chart) here for both `HotpotQA` and `2WikiMultihopQA`.

---

## 4. Earlier Development Runs (`HotpotQA medium_50`, $n = 50$)

Archived for historical traceability from earlier development iterations (pre-`eval_500`, `google-t5/t5-base` 3-epoch `Eva` + 80-stmt PCA on `E1` vs. heuristic `Eva` on `E2`–`E6`):

### 4.1 `medium_50` Comparison (`E0`–`E6`)

| Exp | Configuration | EM | F1 | Accuracy | Avg Retrievals | Avg Latency (s) | Paired $t$-test $p$ vs. `E1` |
|---|---|---:|---:|---:|---:|---:|---:|
| `E0` | Standard RAG (`SR-RAG`, BM25 top-3) | 0.340 | 0.461 | 0.420 | 1.00 | 12.09 | `0.019` (`True`) |
| `E1` *(v5)* | Faithful Original INKER (T5-base `Eva`, 80-stmt PCA) | 0.180 | 0.247 | 0.260 | 5.00 | 9.36 | — |
| `E2` | INKER + Sequence-Calibrated Confidence | 0.220 | 0.316 | 0.300 | 0.74 | 5.08 | `0.485` (`False`) |
| `E3` | `E2` + Adaptive Threshold | 0.240 | 0.345 | 0.300 | 1.08 | 4.25 | `0.322` (`False`) |
| `E4` | `E3` + Hybrid BM25+BGE + CE Rerank | 0.220 | 0.361 | 0.340 | 1.04 | 3.70 | `0.485` (`False`) |
| `E5` | `E4` + Multi-Hop Reasoning State | 0.220 | 0.373 | 0.360 | 1.06 | 3.63 | `0.485` (`False`) |
| `E6` | Full INKER++ (+ CE Verifier & Accumulation) | 0.240 | 0.409 | 0.380 | 1.06 | 3.29 | `0.322` (`False`) |

### 4.2 `medium_50` Ablation Studies (`06_ablation_studies.ipynb`)

| Ablation | Description | EM | F1 | Acc | Avg Retrievals | Latency (s) | $p$ vs. $\theta=0.5$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `abl_theta_0.4_fixed` | Fixed $\theta = 0.4$ (BM25) | 0.220 | 0.326 | 0.300 | 0.52 | 5.47 | `0.569` |
| `abl_theta_0.5_fixed` | Fixed $\theta = 0.5$ (BM25, baseline) | 0.240 | 0.350 | 0.320 | 0.32 | 2.85 | — |
| `abl_theta_0.6_fixed` | Fixed $\theta = 0.6$ (BM25) | 0.240 | 0.348 | 0.300 | 0.12 | 2.40 | `1.000` |
| `abl_theta_adaptive` | Adaptive threshold (BM25) | 0.220 | 0.330 | 0.300 | 0.38 | 2.99 | `0.322` |
| `abl_ret_dense_only` | Adaptive threshold + Dense only (`bge-small`) | 0.200 | 0.329 | 0.300 | 0.40 | 2.66 | `0.485` |
| `abl_ret_hybrid_rrf` | Adaptive threshold + Hybrid BM25+Dense RRF | 0.240 | 0.341 | 0.320 | 0.38 | 3.07 | `1.000` |

---

## 5. Remaining Experimental Scope (Colab Execution Backlog)

1. **Execute Post-Remediation `HotpotQA eval_500`**: Run `02` (resumable RepE PCA + calibrated `t5-large` `Eva`) → `03` (`E1` + `DRAGIN`, reusing `wo-RAG`/`E0`) → `04` (unified `T5 Eva` `E2`–`E6`) → `05` (CPU evaluation, 95% CIs, dual $t$-tests, Fig. 5 & Table 3 plots).
2. **Execute Track B Paper Ablations & `2WikiMultihopQA`**: Run `06_ablation_studies.ipynb` (Table 5 sweep `0.4–0.8`, retrieval modes, Table C.4 `P-only`/`I-only`, Table C.5 `In-only`) and re-run `03`–`05` with `DATASET_NAME = "2wikimultihopqa"` (3,356 real Wikipedia paragraphs already saved on Drive).
3. **Optional Multi-Backbone / Full Wikipedia Scaling**: Evaluate gated `meta-llama/Llama-2-7b-chat-hf` / `13b-chat-hf` and connect remote Elasticsearch 21M English Wikipedia BM25 for `NQ` and `StrategyQA` (Table 2).
