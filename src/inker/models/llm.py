"""LLM backend interfaces and Colab-guarded Hugging Face CausalLM wrapper.

Supports:
- Token-by-token generation with incremental KV-cache (`past_key_values`).
- Hidden-state extraction across monitored layers (default layers 10-25, safely adapted).
- Step-level attention extraction over previously generated tokens for IE-KQF.
- Dynamic precision/quantization (`float16`, `bfloat16`, `4bit`, `8bit`) for Colab GPUs.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import numpy as np

from inker.controller.confidence import resolve_layer_indices
from inker.env import is_running_in_colab


@dataclass(frozen=True)
class TokenStep:
    """Single generated token with internal states required by IE-KRT and IE-KQF."""

    token_id: int
    token_text: str
    hidden_states_by_layer: dict[int, np.ndarray]
    attention_over_generated: list[float] = field(default_factory=list)
    log_prob: float = 0.0
    is_eos: bool = False


class BaseLLMBackend(ABC):
    """Abstract LLM interface decoupled from Hugging Face for clean testing and extensibility."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Identifier of the loaded model."""

    @property
    @abstractmethod
    def monitored_layers(self) -> list[int]:
        """Layer indices monitored by the PCA confidence detector."""

    @abstractmethod
    def generate_stepwise(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        stop_strings: Sequence[str] = ("\nQuestion:",),
    ) -> Iterator[TokenStep]:
        """Yield `TokenStep` objects sequentially for token-level IE-KRT monitoring."""

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        stop_strings: Sequence[str] = ("\nQuestion:",),
    ) -> str:
        """Generate a plain text completion (used for IE-KQF external knowledge I and E0 RAG)."""


class HuggingFaceCausalLM(BaseLLMBackend):
    """Colab-guarded Hugging Face CausalLM with hidden-state & attention extraction."""

    def __init__(
        self,
        model_name: str,
        precision: str = "4bit",
        layer_start: int = 10,
        layer_end: int = 25,
        device_map: str = "auto",
        hf_token: str | None = None,
        allow_local_load: bool = False,
    ) -> None:
        if not allow_local_load and not is_running_in_colab():
            raise RuntimeError(
                "Refusing to download/load LLM weights outside Google Colab. "
                "Execute model loading exclusively on your connected Colab GPU runtime."
            )

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._model_id = model_name
        self.precision = precision
        token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: dict[str, object] = {
            "device_map": device_map,
            "token": token,
            # Eager attention is required in modern Transformers to return attention tensors.
            "attn_implementation": "eager",
        }

        if precision == "4bit":
            from transformers import BitsAndBytesConfig

            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        elif precision == "8bit":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif precision == "bfloat16":
            load_kwargs["torch_dtype"] = torch.bfloat16
        else:
            load_kwargs["torch_dtype"] = torch.float16

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        self.model.eval()

        num_layers = int(getattr(self.model.config, "num_hidden_layers", 32))
        self._monitored_layers = resolve_layer_indices(
            num_layers=num_layers,
            layer_start=layer_start,
            layer_end=layer_end,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def monitored_layers(self) -> list[int]:
        return list(self._monitored_layers)

    def extract_last_token_hidden_states(
        self,
        texts: Sequence[str],
        max_length: int = 128,
    ) -> dict[int, np.ndarray]:
        """Extract final-token hidden states across monitored layers for PCA calibration."""
        import torch

        collected: dict[int, list[np.ndarray]] = {l: [] for l in self._monitored_layers}
        device = next(self.model.parameters()).device

        with torch.no_grad():
            for text in texts:
                encoded = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                ).to(device)
                out = self.model(**encoded, output_hidden_states=True, use_cache=False)
                # hidden_states[0] is embeddings; hidden_states[l + 1] is transformer layer l
                for l in self._monitored_layers:
                    vec = out.hidden_states[l + 1][0, -1, :].detach().float().cpu().numpy()
                    collected[l].append(vec)

        return {l: np.stack(vecs, axis=0) for l, vecs in collected.items()}

    def generate_stepwise(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        stop_strings: Sequence[str] = ("\nQuestion:",),
    ) -> Iterator[TokenStep]:
        """Greedy token-by-token generation using KV-cache with hidden-state & attention capture."""
        import torch

        device = next(self.model.parameters()).device
        encoded = self.tokenizer(prompt, return_tensors="pt").to(device)
        input_ids = encoded["input_ids"]
        prompt_len = int(input_ids.shape[1])

        past_key_values = None
        next_input_ids = input_ids
        generated_ids: list[int] = []
        prev_decoded = ""

        with torch.no_grad():
            for step in range(max_new_tokens):
                out = self.model(
                    input_ids=next_input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                    output_attentions=True,
                )
                past_key_values = out.past_key_values

                logits = out.logits[0, -1, :]
                log_probs = torch.log_softmax(logits.float(), dim=-1)
                next_token_id = int(torch.argmax(logits).item())
                token_log_prob = float(log_probs[next_token_id].item())

                is_eos = next_token_id == self.tokenizer.eos_token_id
                if is_eos:
                    token_text = ""
                else:
                    # Incremental prefix decoding preserves SentencePiece/BPE leading spaces
                    # (Mistral & LLaMA-2 strip leading spaces when decoding a single token ID).
                    generated_ids.append(next_token_id)
                    new_decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                    token_text = new_decoded[len(prev_decoded) :]
                    prev_decoded = new_decoded

                hidden_by_layer: dict[int, np.ndarray] = {}
                for l in self._monitored_layers:
                    hidden_by_layer[l] = (
                        out.hidden_states[l + 1][0, -1, :].detach().float().cpu().numpy()
                    )

                # Mean-head attention from current token over previously generated tokens
                attn_over_gen: list[float] = []
                if out.attentions and step > 0:
                    last_layer_attn = out.attentions[-1][0, :, -1, :].mean(dim=0)
                    gen_slice = last_layer_attn[prompt_len : prompt_len + step]
                    attn_over_gen = [float(x) for x in gen_slice.detach().float().cpu().tolist()]

                yield TokenStep(
                    token_id=next_token_id,
                    token_text=token_text,
                    hidden_states_by_layer=hidden_by_layer,
                    attention_over_generated=attn_over_gen,
                    log_prob=token_log_prob,
                    is_eos=is_eos,
                )

                if is_eos:
                    break

                if any(stop in prev_decoded for stop in stop_strings):
                    break

                next_input_ids = torch.tensor([[next_token_id]], device=device, dtype=torch.long)

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        stop_strings: Sequence[str] = ("\nQuestion:",),
    ) -> str:
        """Plain greedy completion without hidden-state/attention overhead."""
        import torch

        device = next(self.model.parameters()).device
        encoded = self.tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = int(encoded["input_ids"].shape[1])

        with torch.no_grad():
            output_ids = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        gen_ids = output_ids[0, prompt_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        for stop in stop_strings:
            if stop in text:
                text = text.split(stop, 1)[0]
        return text.strip()
