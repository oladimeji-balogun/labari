"""AfriTeVa V2 / mT5 seq2seq adapter (SPEC.md 7.5): one encoder-decoder model for both tasks,
task and language distinguished only by an input prefix (`format_source`).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from transformers import (
    AutoModelForSeq2SeqLM,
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


@register_adapter("seq2seq")
class Seq2SeqAdapter:
    """AfriTeVa V2 / mT5-family adapter. `score_topics` scores each of the 7 labels as a
    decoder target (encoder run once, decoder run once per label) and returns the summed
    token log-probability. `generate_headlines` beam-searches with the configured decode
    settings, sorting inputs by length first to cut padding, then restoring the original
    order.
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
        self.model = (
            model
            if model is not None
            else AutoModelForSeq2SeqLM.from_pretrained(config.model.hf_id)
        )
        self.name = f"seq2seq:{config.model.hf_id}"
        self.device = torch.device(pick_device(config))
        self.model.to(self.device)
        self.training_log: list[dict[str, float]] = []
        self._label_ids = [
            self.tokenizer(label, return_tensors="pt").input_ids.to(self.device) for label in LABELS
        ]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    # -- topic scoring -----------------------------------------------------------------

    def score_topics(self, texts: Sequence[str], languages: Sequence[str]) -> np.ndarray:
        if len(texts) != len(languages):
            raise ValueError(f"length mismatch: {len(texts)} texts vs {len(languages)} languages")
        if not texts:
            return np.zeros((0, len(LABELS)), dtype=np.float32)

        self.model.eval()
        batch_size = self.config.train.batch_size
        scores = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                chunk_texts = texts[start : start + batch_size]
                chunk_languages = languages[start : start + batch_size]
                sources = [
                    format_source(TASK_TOPIC, language, text)
                    for text, language in zip(chunk_texts, chunk_languages, strict=True)
                ]
                encoded = self.tokenizer(
                    sources,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.config.model.max_source_tokens,
                ).to(self.device)

                n = len(chunk_texts)
                encoder_outputs = self.model.get_encoder()(
                    input_ids=encoded.input_ids, attention_mask=encoded.attention_mask
                )
                for label_index, label_ids in enumerate(self._label_ids):
                    target_ids = label_ids.expand(n, -1).contiguous()
                    outputs = self.model(
                        encoder_outputs=encoder_outputs,
                        attention_mask=encoded.attention_mask,
                        labels=target_ids,
                    )
                    log_probs = torch.log_softmax(outputs.logits, dim=-1)
                    token_log_probs = torch.gather(log_probs, 2, target_ids.unsqueeze(-1)).squeeze(
                        -1
                    )
                    scores[start : start + n, label_index] = (
                        token_log_probs.sum(dim=-1).cpu().numpy()
                    )
        return scores

    # -- headline generation -------------------------------------------------------------

    def generate_headlines(
        self, texts: Sequence[str], languages: Sequence[str], decode: DecodeConfig
    ) -> list[list[str]]:
        if len(texts) != len(languages):
            raise ValueError(f"length mismatch: {len(texts)} texts vs {len(languages)} languages")
        if not texts:
            return []

        self.model.eval()
        sources = [
            format_source(TASK_HEADLINE, language, text)
            for text, language in zip(texts, languages, strict=True)
        ]
        order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
        sorted_sources = [sources[i] for i in order]

        batch_size = self.config.train.batch_size
        decoded: list[str] = []
        with torch.no_grad():
            for start in range(0, len(sorted_sources), batch_size):
                chunk = sorted_sources[start : start + batch_size]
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
                )
                decoded.extend(self.tokenizer.batch_decode(generated, skip_special_tokens=True))

        k = decode.num_return_sequences
        result: list[list[str]] = [[] for _ in sources]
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
                    "source": format_source(TASK_TOPIC, row[LANGUAGE_COLUMN], row[TEXT_COLUMN]),
                    "target": row[LABEL_COLUMN],
                    "is_topic": True,
                }
            )
            examples.append(
                {
                    "source": format_source(TASK_HEADLINE, row[LANGUAGE_COLUMN], row[TEXT_COLUMN]),
                    "target": row[HEADLINE_COLUMN],
                    "is_topic": False,
                }
            )
        return examples

    def _build_optimizer(self) -> torch.optim.Optimizer:
        train_config = self.config.train
        if train_config.optimizer == "adafactor":
            from transformers.optimization import Adafactor

            return Adafactor(
                self.model.parameters(),
                lr=train_config.learning_rate,
                relative_step=False,
                scale_parameter=False,
            )
        return AdamW(
            self.model.parameters(),
            lr=train_config.learning_rate,
            weight_decay=train_config.weight_decay,
        )

    def _batch_loss(self, batch: list[dict[str, Any]], topic_loss_weight: float) -> torch.Tensor:
        sources = [example["source"] for example in batch]
        targets = [example["target"] for example in batch]
        weights = torch.tensor(
            [topic_loss_weight if example["is_topic"] else 1.0 for example in batch],
            device=self.device,
        )

        encoded = self.tokenizer(
            sources,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.model.max_source_tokens,
        ).to(self.device)
        label_encoded = self.tokenizer(
            text_target=targets,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.model.max_target_tokens,
        ).to(self.device)

        target_ids = label_encoded.input_ids
        masked_labels = target_ids.clone()
        masked_labels[masked_labels == self.tokenizer.pad_token_id] = -100

        outputs = self.model(
            input_ids=encoded.input_ids,
            attention_mask=encoded.attention_mask,
            labels=masked_labels,
        )
        log_probs = torch.log_softmax(outputs.logits, dim=-1)
        token_log_probs = torch.gather(log_probs, 2, target_ids.unsqueeze(-1)).squeeze(-1)
        non_pad_mask = (target_ids != self.tokenizer.pad_token_id).float()
        per_example_nll = -(token_log_probs * non_pad_mask).sum(dim=1)
        return (per_example_nll * weights).sum() / weights.sum()

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame | None = None) -> None:
        """Train on both tasks for `config.train.epochs` epochs. Each epoch resamples
        `len(train)` rows (weighted by `language_sampling_alpha`), expands each into its topic
        and headline example, and runs them through AdamW/Adafactor with linear warmup then
        decay, gradient accumulation, and gradient clipping at 1.0. `dev`, if given, is scored
        for a monitoring-only loss after each epoch.
        """
        train_config = self.config.train
        set_seed(self.seed)
        self.model.train()
        optimizer = self._build_optimizer()

        languages = list(train[LANGUAGE_COLUMN])
        n_rows = max(1, len(train))
        examples_per_epoch = n_rows * 2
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
        resolved = Path(path)
        resolved.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), resolved / "model.pt")

    def load(self, path: str | Path) -> None:
        resolved = Path(path)
        state_dict = torch.load(resolved / "model.pt", map_location=self.device)
        self.model.load_state_dict(state_dict)
