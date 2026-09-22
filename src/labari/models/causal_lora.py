"""Causal LM adapter with LoRA (Qwen family) (SPEC.md 7.5): a decoder LLM with LoRA on
attention projections, prompted with an instruction, the language/task cue, and the article;
loss only on the target tokens (the prompt itself is masked out).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig as PeftLoraConfig
from peft import PeftModel, TaskType, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from torch.optim import AdamW
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from labari.config import Config, DecodeConfig
from labari.constants import (
    HEADLINE_COLUMN,
    LABEL_COLUMN,
    LABELS,
    LANGUAGE_COLUMN,
    TASK_HEADLINE,
    TASK_TOPIC,
    TEXT_COLUMN,
)
from labari.models.registry import register_adapter
from labari.models.sampling import sample_training_order
from labari.tasks.formatting import format_source
from labari.utils.device import pick_device
from labari.utils.seed import set_seed

logger = logging.getLogger(__name__)

# A reasonable default for Llama/Qwen-family attention projection naming. Architectures that
# name theirs differently (e.g. GPT-2's fused `c_attn`) must set `model.lora.target_modules`.
_DEFAULT_TARGET_MODULES = ("q_proj", "v_proj")

_INSTRUCTIONS = {
    TASK_TOPIC: "Classify the topic of this news article. Respond with exactly one label.",
    TASK_HEADLINE: "Write a concise headline for this news article, in the same language.",
}


def _build_prompt(task: str, language: str, text: str) -> str:
    """An instruction, then the task/language cue and article (via `format_source`, so task
    and language cues stay consistent with the seq2seq adapter), then a cue for the answer.
    """
    source = format_source(task, language, text)
    return f"{_INSTRUCTIONS[task]}\n{source}\nAnswer:"


@register_adapter("causal_lora")
class CausalLoRAAdapter:
    """Decoder LLM (Qwen family) with LoRA on attention projections; base weights frozen.

    `score_topics` scores each label as a prompt continuation via its full log-likelihood.
    This is the general form the spec describes; the first-token shortcut it also allows (when
    every label's first token differs) is a documented future optimisation, not implemented
    here, since it must be verified equivalent before use. `generate_headlines` left-pads for
    batched generation, per spec.
    """

    def __init__(
        self,
        config: Config,
        seed: int,
        tokenizer: PreTrainedTokenizerBase | None = None,
        model: PreTrainedModel | None = None,
    ) -> None:
        self.config = config
        self.seed = seed
        set_seed(seed)

        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else AutoTokenizer.from_pretrained(config.model.hf_id)
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = (
            model if model is not None else AutoModelForCausalLM.from_pretrained(config.model.hf_id)
        )
        target_modules = list(config.model.lora.target_modules) or list(_DEFAULT_TARGET_MODULES)
        lora_config = PeftLoraConfig(
            r=config.model.lora.r,
            lora_alpha=config.model.lora.alpha,
            lora_dropout=config.model.lora.dropout,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
        )
        self.model: PeftModel = get_peft_model(base_model, lora_config)

        self.name = f"causal_lora:{config.model.hf_id}"
        self.device = torch.device(pick_device(config))
        self.model.to(self.device)
        self.training_log: list[dict[str, float]] = []

    def num_parameters(self) -> int:
        """Total parameters of the scored model (frozen base + LoRA) as loaded."""
        return sum(p.numel() for p in self.model.parameters())

    def num_trainable_parameters(self) -> int:
        """LoRA-only trainable parameter count; the base model stays frozen."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    # -- topic scoring -----------------------------------------------------------------

    def score_topics(self, texts: Sequence[str], languages: Sequence[str]) -> np.ndarray:
        if len(texts) != len(languages):
            raise ValueError(f"length mismatch: {len(texts)} texts vs {len(languages)} languages")
        if not texts:
            return np.zeros((0, len(LABELS)), dtype=np.float32)

        self.model.eval()
        max_source = self.config.model.max_source_tokens
        scores = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
        with torch.no_grad():
            for row_index, (text, language) in enumerate(zip(texts, languages, strict=True)):
                prompt = _build_prompt(TASK_TOPIC, language, text)
                prompt_ids = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_source,
                    add_special_tokens=False,
                ).input_ids.to(self.device)
                for label_index, label in enumerate(LABELS):
                    scores[row_index, label_index] = self._continuation_log_prob(prompt_ids, label)
        return scores

    def _continuation_log_prob(self, prompt_ids: torch.Tensor, continuation: str) -> float:
        target_ids = self.tokenizer(
            " " + continuation, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(self.device)
        full_ids = torch.cat([prompt_ids, target_ids], dim=1)
        outputs = self.model(input_ids=full_ids)
        log_probs = torch.log_softmax(outputs.logits, dim=-1)
        prompt_len = prompt_ids.shape[1]
        target_len = target_ids.shape[1]
        relevant = log_probs[0, prompt_len - 1 : prompt_len - 1 + target_len, :]
        token_log_probs = torch.gather(relevant, 1, target_ids[0].unsqueeze(-1)).squeeze(-1)
        return float(token_log_probs.sum().item())

    # -- headline generation -------------------------------------------------------------

    def generate_headlines(
        self, texts: Sequence[str], languages: Sequence[str], decode: DecodeConfig
    ) -> list[list[str]]:
        if len(texts) != len(languages):
            raise ValueError(f"length mismatch: {len(texts)} texts vs {len(languages)} languages")
        if not texts:
            return []

        self.model.eval()
        prompts = [
            _build_prompt(TASK_HEADLINE, language, text)
            for text, language in zip(texts, languages, strict=True)
        ]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        sorted_prompts = [prompts[i] for i in order]

        batch_size = self.config.train.batch_size
        decoded: list[str] = []
        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            with torch.no_grad():
                for start in range(0, len(sorted_prompts), batch_size):
                    chunk = sorted_prompts[start : start + batch_size]
                    encoded = self.tokenizer(
                        chunk,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=self.config.model.max_source_tokens,
                    ).to(self.device)
                    generated = self.model.generate(
                        input_ids=encoded.input_ids,
                        attention_mask=encoded.attention_mask,
                        num_beams=decode.num_beams,
                        num_return_sequences=decode.num_return_sequences,
                        max_new_tokens=decode.max_new_tokens,
                        length_penalty=decode.length_penalty,
                        no_repeat_ngram_size=decode.no_repeat_ngram_size,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                    # Left padding means every row's prompt ends at the same column, so a
                    # single slice isolates the newly generated continuation for this chunk.
                    prompt_len = encoded.input_ids.shape[1]
                    new_tokens = generated[:, prompt_len:]
                    decoded.extend(
                        self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                    )
        finally:
            self.tokenizer.padding_side = original_padding_side

        k = decode.num_return_sequences
        result: list[list[str]] = [[] for _ in prompts]
        for local_index, original_index in enumerate(order):
            candidates = decoded[local_index * k : (local_index + 1) * k]
            result[original_index] = list(candidates) if candidates else [""]
        return result

    # -- training --------------------------------------------------------------------

    def _build_examples(self, rows: pd.DataFrame) -> list[dict[str, Any]]:
        examples: list[dict[str, Any]] = []
        for _, row in rows.iterrows():
            examples.append(
                {
                    "prompt": _build_prompt(TASK_TOPIC, row[LANGUAGE_COLUMN], row[TEXT_COLUMN]),
                    "target": row[LABEL_COLUMN],
                    "is_topic": True,
                }
            )
            examples.append(
                {
                    "prompt": _build_prompt(TASK_HEADLINE, row[LANGUAGE_COLUMN], row[TEXT_COLUMN]),
                    "target": row[HEADLINE_COLUMN],
                    "is_topic": False,
                }
            )
        return examples

    def _batch_loss(self, batch: list[dict[str, Any]], topic_loss_weight: float) -> torch.Tensor:
        max_source = self.config.model.max_source_tokens
        max_target = self.config.model.max_target_tokens
        losses: list[torch.Tensor] = []
        weights: list[float] = []
        for example in batch:
            prompt_ids = self.tokenizer(
                example["prompt"],
                return_tensors="pt",
                truncation=True,
                max_length=max_source,
                add_special_tokens=False,
            ).input_ids.to(self.device)
            target_ids = self.tokenizer(
                " " + example["target"],
                return_tensors="pt",
                truncation=True,
                max_length=max_target,
                add_special_tokens=False,
            ).input_ids.to(self.device)
            full_ids = torch.cat([prompt_ids, target_ids], dim=1)
            outputs = self.model(input_ids=full_ids)
            log_probs = torch.log_softmax(outputs.logits, dim=-1)
            prompt_len = prompt_ids.shape[1]
            target_len = target_ids.shape[1]
            relevant = log_probs[0, prompt_len - 1 : prompt_len - 1 + target_len, :]
            token_log_probs = torch.gather(relevant, 1, target_ids[0].unsqueeze(-1)).squeeze(-1)
            losses.append(-token_log_probs.sum())
            weights.append(topic_loss_weight if example["is_topic"] else 1.0)

        weights_tensor = torch.tensor(weights, device=self.device)
        losses_tensor = torch.stack(losses)
        return (losses_tensor * weights_tensor).sum() / weights_tensor.sum()

    def _build_optimizer(self) -> torch.optim.Optimizer:
        train_config = self.config.train
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if train_config.optimizer == "adafactor":
            from transformers.optimization import Adafactor

            return Adafactor(
                trainable_params,
                lr=train_config.learning_rate,
                relative_step=False,
                scale_parameter=False,
            )
        return AdamW(
            trainable_params,
            lr=train_config.learning_rate,
            weight_decay=train_config.weight_decay,
        )

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame | None = None) -> None:
        """Train the LoRA weights on both tasks (the base model stays frozen throughout).
        Same epoch/resampling/gradient-accumulation structure as the seq2seq adapter (SPEC.md
        7.6): each epoch resamples `len(train)` rows (weighted by `language_sampling_alpha`),
        computes loss only over each example's target tokens (the prompt contributes no loss),
        and scales topic examples by `topic_loss_weight`.
        """
        train_config = self.config.train
        set_seed(self.seed)
        self.model.train()
        optimizer = self._build_optimizer()

        languages = list(train[LANGUAGE_COLUMN])
        examples_per_epoch = max(1, len(train)) * 2
        batches_per_epoch = max(1, -(-examples_per_epoch // train_config.batch_size))
        total_steps = max(
            1, -(-(batches_per_epoch * train_config.epochs) // train_config.grad_accum_steps)
        )
        warmup_steps = max(1, int(total_steps * train_config.warmup_ratio))
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        self.training_log = []
        for epoch in range(train_config.epochs):
            row_order = sample_training_order(
                languages, train_config.language_sampling_alpha, len(train), self.seed + epoch
            )
            epoch_rows = train.iloc[row_order].reset_index(drop=True)
            examples = self._build_examples(epoch_rows)

            epoch_loss_sum = 0.0
            optimizer.zero_grad()
            for step, batch_start in enumerate(
                range(0, len(examples), train_config.batch_size), start=1
            ):
                batch = examples[batch_start : batch_start + train_config.batch_size]
                loss = self._batch_loss(batch, train_config.topic_loss_weight)
                (loss / train_config.grad_accum_steps).backward()
                epoch_loss_sum += loss.item()
                if step % train_config.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            entry = {"epoch": float(epoch), "loss": epoch_loss_sum / max(1, len(examples))}
            if dev is not None and len(dev) > 0:
                entry["dev_loss"] = self._eval_loss(dev)
            self.training_log.append(entry)
            logger.info("epoch %d: %s", epoch, entry)

        self.model.eval()

    def _eval_loss(self, dev: pd.DataFrame) -> float:
        self.model.eval()
        examples = self._build_examples(dev)
        total = 0.0
        with torch.no_grad():
            for batch_start in range(0, len(examples), self.config.train.batch_size):
                batch = examples[batch_start : batch_start + self.config.train.batch_size]
                total += self._batch_loss(batch, self.config.train.topic_loss_weight).item()
        self.model.train()
        n_batches = max(1, -(-len(examples) // self.config.train.batch_size))
        return total / n_batches

    # -- persistence -------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist only the LoRA adapter weights (`peft`'s own format), not the base model."""
        self.model.save_pretrained(str(path))

    def load(self, path: str | Path) -> None:
        """Restore LoRA weights saved by `save` into this (already-constructed) adapter."""
        state_dict = load_file(Path(path) / "adapter_model.safetensors")
        set_peft_model_state_dict(self.model, state_dict)
