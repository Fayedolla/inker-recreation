# System Architecture — INKER & INKER++

This document maps the verified INKER paper methodology (Zhou et al., IPM 2026) and the proposed INKER++ research improvements onto `src/inker/`.

## Package Structure (`src/inker/`)

```text
src/inker/
├── config.py          # Shared Pydantic/YAML config schema, seed control, Colab/Drive path resolution
├── env.py             # Dynamic Colab runtime & GPU/VRAM detection (never runs GPU workloads locally)
├── models/            # HuggingFace LLM wrapper with hidden-state (layers 10-25), attention extraction, and continuation
├── retrieval/         # Original Elasticsearch BM25 (top-k=3) + INKER++ dense/hybrid RRF/cross-encoder reranker
├── controller/        # IE-KRT: Eva (T5-large interface), PCA confidence detector, stop-word s_i, adaptive threshold
├── formulation/       # IE-KQF: Attention-based internal phrase extractor (P) + external LLM prompt extractor (I)
├── reasoning/         # INKER++ multi-hop reasoning state tracker + evidence verification module
├── pipeline/          # E0 (Standard RAG), E1 (Faithful Original INKER), E2-E6 (INKER++)
└── evaluation/        # EM, F1, Accuracy, retrieval count/frequency, latency, token usage, paired t-tests, resumable logs
```

## Faithful Original INKER (`E1`) Dataflow

1. **Pre-generation (`Eva`)**: Compute static query complexity $E \in [0, 1]$ from input query $Q$.
2. **Token-by-Token Generation (`models`)**:
   - At each step $i$, record hidden states $R_i = \{r_{i,l}\}_{l=10}^{25}$ and attention weights over generated tokens $t_1 \dots t_{i-1}$.
3. **IE-KRT Trigger (`controller`)**:
   - Project $r_{i,l}$ onto layer-wise PCA confidence vector $v_{c,l}$, mean-pool across layers, and scale to obtain $\tilde{m}_i \in [0, 1]$.
   - Compute stop-word indicator $s_i \in \{0, 1\}$ (DRAGIN stop-word set).
   - Compute $K(t_i) = (E - \tilde{m}_i) \cdot s_i$.
   - If $K(t_i) > \theta$ (default $\theta = 0.5$ per Table 5), truncate generation at $t_i$.
4. **IE-KQF Query Formulation (`formulation`)**:
   - Extract high-attention previous tokens and apply lexical rules to form phrases $P$.
   - Prompt the LLM with Fig. 3 / Fig. D.6 template $R$ on original query $Q$ to produce external key information $I$.
   - Construct $q^+ = \text{concat}(P, I)$ and log $P$, $I$, and $q^+$.
5. **Retrieval (`retrieval`)**:
   - Query Elasticsearch BM25 over English Wikipedia (`top_k = 3`).
6. **Continual Generation (`pipeline`)**:
   - Format the Fig. 4 Truncation Point Answer template with `[Examples]`, `Question`, `Context` (truncated prefix), and `[Retrieved Doc]`.
   - Re-prefill context and continue generating from the truncation point, repeating IE-KRT monitoring until completion or $L_{\max}$ / `max_retrieval_calls`.

## INKER++ (`E2`–`E6`) Pluggable Extensions

All improvements are isolated in separate classes/modules and toggled via `configs/inker_plus.yaml` without altering `E1` classes:

1. **Improved Confidence (`E2`)**: $C_i = \alpha C_{\text{hidden}} + \beta C_{\text{prob}} + \gamma C_{\text{consistency}}$ with calibrated normalization.
2. **Adaptive Threshold (`E3`)**: Dynamic $\theta_i$ conditioned on query complexity $E$, uncertainty, and cumulative retrieval cost.
3. **Hybrid Retrieval (`E4`)**: BM25 + dense vector retrieval fused with Reciprocal Rank Fusion (RRF) and optional cross-encoder reranking.
4. **Multi-hop Reasoning State (`E5`)**: Structured state tracking original question, partial answer, established facts, missing info, retrieved evidence, and unresolved subquestions to guide IE-KQF.
5. **Evidence Verification (`E6`)**: Checks claim support, passage relevance, and inter-document conflict before accepting evidence or triggering follow-up retrieval.
