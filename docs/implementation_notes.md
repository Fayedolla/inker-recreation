# Implementation Notes & Deviations Log

This document records every engineering decision, missing paper artifact, implementation assumption, and hardware constraint encountered while reproducing INKER (Zhou et al., IPM 2026) and developing INKER++.

## 1. Strict Research Integrity Rules

- **Paper-Specified vs. Assumed**: Every hyperparameter, prompt, or heuristic not explicitly published in the PDF is flagged below as an **Implementation Assumption**.
- **No Silent Local GPU Execution**: All model inference, fine-tuning, and benchmark runs execute exclusively on the connected Google Colab runtime.
- **No Silent Model Substitution**: If the connected Colab GPU (e.g., 16 GB T4) requires quantization (4-bit/8-bit) or a smaller smoke-test model, it will be logged in experiment metadata and never reported as an exact FP16 reproduction of LLaMA-2-13B-Chat.

## 2. Documented Missing Artifacts & Assumptions (from Phase 0 PDF Audit)

1. **Query Complexity Evaluator (`Eva`, `t5-large`)**:
   - *Paper*: Fine-tuned `t5-large` (Table B.3: lr `3e-5`, max len `384`, stride `128`, batch `32`/`100`, AdamW wd `0.01`, `15` epochs) following Adaptive-RAG (Jeong et al., 2024). Table C.7 shows calibrated multi-hop HotpotQA complexity scores (`0.72` and `0.85`).
   - *Missing*: Trained weights, exact training queries, and discrete-to-continuous mapping for $E \in [0, 1]$.
   - *Implementation*: Fine-tuned `google-t5/t5-large` in `02_model_setup.ipynb` on 1,200 distinct non-overlapping queries (400 HotpotQA train, 400 SQuAD train, 400 distinct short simple factual queries from `nq_open` train), stratified 85/15 train/val split, `doc_stride=128`, `eval_batch_size=100`, `CrossEntropyLoss(label_smoothing=0.1)`, early stopping (`patience=3`), atomic per-epoch Drive checkpointing (`EvaTrainingCheckpointManager`), and softmax temperature calibration (`T = 1.5`) mapping class probabilities via $E = 0.0 \cdot P(A) + 0.5 \cdot P(B) + 1.0 \cdot P(C)$. An explicitly labeled `HeuristicComplexityEvaluator` surrogate is used only in CPU unit tests.

2. **PCA Confidence Representation Detector**:
   - *Paper*: Layers 10–25, `scikit-learn` PCA (`n_components=1` per layer) on 1,024 paired confident/unconfident statements across 27 topics from CtrlA (Liu et al., 2025; prompt in Fig. A.1), combined with predefined confident/unconfident instructions and truncated mid-sentence (Appendix B, p. 14). Table C.7 (p. 16) requires confident generations to be able to score *"All values > 0.5"*.
   - *Missing*: Exact filtered 1,024-entry GPT-4 file, exact `scale(...)` formula in Eq. (2), and eigenvector sign-disambiguation rule.
   - *Implementation*:
     - Enforces Fig. A.1 Rules (1) & (2) programmatically via `validate_ctrla_statements()` (zero occurrences of `confident`, `unconfident`, `insecure`; `<= 20` words) and applies mid-sentence prefix truncation (`truncate_statement_prefixes()`).
     - Fits 1-PC PCA on symmetric RepE paired differences `[pos - neg; -(pos - neg)]` (Zou et al., 2023) to cancel orthogonal topic variance, oriented so confident projections exceed unconfident ones, with an unwrapped domain-aligned calibration anchor (`calib_mean`, `calib_std`) to prevent instruction-prefix prompt shift.
     - Uses calibration-anchored sigmoid scaling (`scale_score(..., mode="calibrated_sigmoid")`), which satisfies Table C.7 (allowing all tokens in a confident sequence to exceed `0.5` while uncertain tokens drop to `~0.15–0.35`), unlike sequence min-max which forces `min(seq) == 0.0`.
     - Adapts layer range safely if a model has fewer than 26 layers and checkpoints hidden-state extraction atomically every 64 statements (`extract_hidden_states_resumable`).

3. **IE-KQF Internal Phrase Extraction ($P$) & Subword Stop-Words ($s_i$)**:
   - *Paper*: High-attention previous tokens $t_{i-1}..t_1$ (Sec. 3.3, following DRAGIN) expanded into coherent phrases via lexical rules; stop-word indicator $s_i \in \{0, 1\}$.
   - *Missing*: Exact attention layer/head aggregation, top-$k$ cutoff, and exact lexical phrase grammar.
   - *Implementation*: Aggregates last-layer mean-head attention weights over previously generated tokens, merges SentencePiece/BPE subwords into whitespace-delimited word spans (`_merge_subwords_to_words`), selects top `top_attention_ratio = 0.2` non-stopword candidates, and expands each candidate across contiguous content-word / prepositional neighbors (up to 5 words) before merging overlapping spans (deterministic, pure Python — no `spacy` dependency). Excludes the hallucinated triggering token $t_i$ by default per Sec. 3.3 & Table C.7 Case #2 (with an optional `include_trigger_token_in_p=True` flag that preserves real attention weights). Subword stop-word filtering (`stopwords.py`) removes contraction and lowercase suffix fragments (`'t`, `n't`, `'s`, `ing`, `ed`, `ly`, `tion`) while preserving pure digits (Mistral-7B single-digit year tokens `" 1", "9", "9", "1"`) and capitalized standalone words.

4. **Continual Generation, Prompt Format & INKER++ Calibration**:
   - *Paper*: Token-by-token generation, truncate at $t_i$, inject retrieved docs into Fig. 4 template (`Context:[prefix]`, `[Retrieved Doc]`, `Answer in the same format as before.`), continue from truncation point; Table A.1 states 6 ICL examples while Appendix D prints 4/5/5/5 verbatim (transcribed verbatim in `prompts.py`).
   - *Engineering Note*: We append a single clean `Answer:` base-model completion cue to Fig. 4 without duplicating `{prefix}`, rebuild KV-cache on re-prefill, and track exact subword `tokens_generated` and total `consumed_tokens` (prompt + continuation + non-cached `IE-KQF` extraction + generation, matching Fig. 5).
   - *INKER++ Fairness & Best-Option Design*: `E1`–`E6` and `06` ablations share the exact same calibrated `T5 Eva` checkpoint and `max_retrieval_calls = 5`; `E0`–`E3` and `DRAGIN` share BM25 `top_k = 3` (`top_k = 4` hybrid + question-anchored cross-encoder reranking is isolated to `E4`–`E6`); `E2`–`E6` use temperature-calibrated token probability (`prob_calibration = "temperature"`, `T = 1.5`) so 95%-confident tokens are never forced to `0.0`.

5. **Elasticsearch BM25 & English Wikipedia Corpus**:
   - *Paper*: Elasticsearch BM25 over English Wikipedia (`top_k = 3`).
   - *Colab Constraint*: Hosting a full 21M-passage English Wikipedia Elasticsearch index inside a standard Colab T4 VM (~78–100 GB disk, ~12.7 GB RAM) is resource-tight. We will preserve the exact `ElasticsearchBM25Retriever` interface for full/remote Elasticsearch while also supporting a documented local BM25/subset index for smoke tests and Colab RAM limits, always logging the exact corpus and backend used.

6. **Colab T4 GPU Memory Considerations**:
   - A standard Colab T4 has **15–16 GB VRAM**:
     - `LLaMA-2-7B-Chat` / `Mistral-7B`: ~14 GB in FP16 (tight once KV-cache + hidden states + attentions are enabled); **4-bit/8-bit quantization (`bitsandbytes`)** is likely needed on T4 for stable execution.
     - `LLaMA-2-13B-Chat`: ~26 GB in FP16 (cannot fit in FP16 on a T4; requires 4-bit quantization or an L4/A100 runtime).
     - `LLaMA-2` models are gated on Hugging Face and require a user HF token (loaded via Colab Secrets / environment variable, never committed).
