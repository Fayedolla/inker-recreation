# Implementation Notes & Deviations Log

This document records every engineering decision, missing paper artifact, implementation assumption, and hardware constraint encountered while reproducing INKER (Zhou et al., IPM 2026) and developing INKER++.

## 1. Strict Research Integrity Rules

- **Paper-Specified vs. Assumed**: Every hyperparameter, prompt, or heuristic not explicitly published in the PDF is flagged below as an **Implementation Assumption**.
- **No Silent Local GPU Execution**: All model inference, fine-tuning, and benchmark runs execute exclusively on the connected Google Colab runtime.
- **No Silent Model Substitution**: If the connected Colab GPU (e.g., 16 GB T4) requires quantization (4-bit/8-bit) or a smaller smoke-test model, it will be logged in experiment metadata and never reported as an exact FP16 reproduction of LLaMA-2-13B-Chat.

## 2. Documented Missing Artifacts & Assumptions (from Phase 0 PDF Audit)

1. **Query Complexity Evaluator (`Eva`, `t5-large`)**:
   - *Paper*: Fine-tuned `t5-large` (Table B.3: lr `3e-5`, max len `384`, stride `128`, batch `32`/`100`, AdamW wd `0.01`, `15` epochs) following Adaptive-RAG (Jeong et al., 2024).
   - *Missing*: Trained weights and exact mapping from classifier outputs to continuous $E \in [0, 1]$.
   - *Assumption*: Implement a modular `Eva` interface supporting (a) fine-tuned `t5-large` checkpoint (expected complexity score from class probabilities $P(\text{no}) \cdot 0 + P(\text{single}) \cdot 0.5 + P(\text{multi}) \cdot 1.0$) and (b) an explicitly labeled fallback/surrogate only when no trained checkpoint is loaded.

2. **PCA Confidence Representation Detector**:
   - *Paper*: Layers 10–25, `scikit-learn==1.4.2` PCA (`n_components=1` per layer) on 1,024 paired GPT-4 confident/unconfident statements across 27 topics from CtrlA (Liu et al., 2025; prompt in Fig. A.1).
   - *Missing*: Exact filtered 1,024-entry file, exact `scale(...)` formula in Eq. (2), and eigenvector sign-disambiguation rule.
   - *Assumption*:
     - Adapt layer range safely if a model has fewer than 26 layers (configurable `layer_start`, `layer_end`).
     - Orient each layer's principal component $v_{c,l}$ so the mean projection of confident calibration statements exceeds unconfident ones.
     - Document and standardize `scale(...)` (min-max normalization with running/calibration bounds clipped to $[0, 1]$) and unit-test edge cases (e.g., first token $i=0$).

3. **IE-KQF Internal Phrase Extraction ($P$)**:
   - *Paper*: High-attention previous tokens (following DRAGIN) expanded into coherent phrases via lexical rules.
   - *Missing*: Exact attention layer/head aggregation, top-$k$ threshold, and exact lexical rules.
   - *Assumption*: Aggregate last-layer (or configurable layer) mean-head attention weights over generated prefix tokens, select top-attention non-stopword tokens, and expand to noun/entity/content-word phrases via `spacy` (or deterministic regex/POS window fallback).

4. **Continual Generation & KV-Cache**:
   - *Paper*: Token-by-token generation, truncate at $t_i$, inject retrieved docs into Fig. 4 template, continue from truncation point.
   - *Engineering Note*: Because the prompt prefix changes when `[Retrieved Doc]` is inserted, the KV-cache must be rebuilt/re-prefilled for the enriched Fig. 4 prompt, and `output_hidden_states=True, output_attentions=True` increases VRAM usage (requires eager attention or SDPA-compatible attention extraction). We will explicitly benchmark memory overhead on the Colab T4 in Phase 2.

5. **Elasticsearch BM25 & English Wikipedia Corpus**:
   - *Paper*: Elasticsearch BM25 over English Wikipedia (`top_k = 3`).
   - *Colab Constraint*: Hosting a full 21M-passage English Wikipedia Elasticsearch index inside a standard Colab T4 VM (~78–100 GB disk, ~12.7 GB RAM) is resource-tight. We will preserve the exact `ElasticsearchBM25Retriever` interface for full/remote Elasticsearch while also supporting a documented local BM25/subset index for smoke tests and Colab RAM limits, always logging the exact corpus and backend used.

6. **Colab T4 GPU Memory Considerations**:
   - A standard Colab T4 has **15–16 GB VRAM**:
     - `LLaMA-2-7B-Chat` / `Mistral-7B`: ~14 GB in FP16 (tight once KV-cache + hidden states + attentions are enabled); **4-bit/8-bit quantization (`bitsandbytes`)** is likely needed on T4 for stable execution.
     - `LLaMA-2-13B-Chat`: ~26 GB in FP16 (cannot fit in FP16 on a T4; requires 4-bit quantization or an L4/A100 runtime).
     - `LLaMA-2` models are gated on Hugging Face and require a user HF token (loaded via Colab Secrets / environment variable, never committed).
