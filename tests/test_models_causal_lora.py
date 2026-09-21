"""CausalLoRAAdapter: the shared conformance suite against a tiny, offline GPT-2 model (a
byte-level ByT5 tokenizer needs no downloads), plus LoRA/training-specific checks.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import pandas as pd  # noqa: E402

from adapter_conformance import AdapterConformanceTests  # noqa: E402
from labari.config import Config, LoraConfig, ModelConfig, TrainConfig  # noqa: E402
from labari.models.causal_lora import CausalLoRAAdapter  # noqa: E402


def _tiny_tokenizer_and_model():
    from transformers import ByT5Tokenizer, GPT2Config, GPT2LMHeadModel

    tokenizer = ByT5Tokenizer()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_embd=16,
        n_layer=1,
        n_head=2,
        n_positions=256,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    torch.manual_seed(0)
    model = GPT2LMHeadModel(config)
    return tokenizer, model


def _make_tiny_adapter(train: TrainConfig | None = None) -> CausalLoRAAdapter:
    tokenizer, model = _tiny_tokenizer_and_model()
    config = Config(
        model=ModelConfig(
            adapter="causal_lora",
            hf_id="tiny-test-gpt2",
            # The tiny GPT-2 config below has n_positions=256; keep well under that.
            max_source_tokens=64,
            max_target_tokens=16,
            lora=LoraConfig(r=4, alpha=8, dropout=0.0, target_modules=("c_attn",)),
        ),
        train=train or TrainConfig(epochs=1, batch_size=2, grad_accum_steps=1),
    )
    return CausalLoRAAdapter(config, seed=0, tokenizer=tokenizer, model=model)


class TestCausalLoRAAdapterConformance(AdapterConformanceTests):
    @pytest.fixture
    def adapter_factory(self):
        return _make_tiny_adapter


def test_device_follows_pick_device_not_hardcoded() -> None:
    # See the identical test in test_models_seq2seq.py for why this compares against
    # pick_device's own output rather than a hardcoded device name.
    from labari.utils.device import pick_device

    adapter = _make_tiny_adapter()
    assert adapter.device == torch.device(pick_device(adapter.config))


def test_num_parameters_and_trainable_parameters() -> None:
    adapter = _make_tiny_adapter()
    assert adapter.num_parameters() > 0
    assert 0 < adapter.num_trainable_parameters() < adapter.num_parameters()


def _repeated_frame(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [f"r{i}" for i in range(n)],
            "language": ["hau"] * n,
            "text": ["short article text"] * n,
            "headline": ["short headline"] * n,
            "label": ["business"] * n,
        }
    )


def test_fit_only_updates_lora_parameters_base_stays_frozen() -> None:
    adapter = _make_tiny_adapter(
        train=TrainConfig(epochs=2, batch_size=2, grad_accum_steps=1, learning_rate=1e-1)
    )
    frozen_before = {
        name: p.clone() for name, p in adapter.model.named_parameters() if not p.requires_grad
    }
    lora_before = {
        name: p.clone() for name, p in adapter.model.named_parameters() if p.requires_grad
    }

    adapter.fit(_repeated_frame(4))

    for name, p in adapter.model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p, frozen_before[name])
    lora_changed = any(
        not torch.equal(p, lora_before[name])
        for name, p in adapter.model.named_parameters()
        if p.requires_grad
    )
    assert lora_changed


def test_fit_reduces_loss_on_a_trivially_repeated_dataset() -> None:
    train = _repeated_frame(8)

    short_run = _make_tiny_adapter(
        train=TrainConfig(epochs=1, batch_size=4, grad_accum_steps=1, learning_rate=1e-1)
    )
    short_run.fit(train)
    first_epoch_loss = short_run.training_log[0]["loss"]

    long_run = _make_tiny_adapter(
        train=TrainConfig(epochs=8, batch_size=4, grad_accum_steps=1, learning_rate=1e-1)
    )
    long_run.fit(train)
    assert long_run.training_log[-1]["loss"] < first_epoch_loss


def test_fit_with_dev_records_a_monitoring_only_dev_loss() -> None:
    adapter = _make_tiny_adapter(train=TrainConfig(epochs=1, batch_size=2, grad_accum_steps=1))
    adapter.fit(_repeated_frame(4), dev=_repeated_frame(2))
    assert "dev_loss" in adapter.training_log[0]
    assert adapter.training_log[0]["dev_loss"] >= 0
