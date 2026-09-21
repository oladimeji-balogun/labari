"""Seq2SeqAdapter: the shared conformance suite against a tiny, offline T5 model (a byte-level
ByT5 tokenizer needs no downloads), plus adapter-specific training checks.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import pandas as pd  # noqa: E402

from adapter_conformance import AdapterConformanceTests  # noqa: E402
from labari.config import Config, ModelConfig, TrainConfig  # noqa: E402
from labari.models.seq2seq import Seq2SeqAdapter  # noqa: E402


def _tiny_tokenizer_and_model():
    from transformers import ByT5Tokenizer, T5Config, T5ForConditionalGeneration

    tokenizer = ByT5Tokenizer()
    config = T5Config(
        vocab_size=len(tokenizer),
        d_model=16,
        d_ff=32,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        d_kv=8,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        decoder_start_token_id=tokenizer.pad_token_id,
    )
    torch.manual_seed(0)
    model = T5ForConditionalGeneration(config)
    return tokenizer, model


def _make_tiny_adapter(train: TrainConfig | None = None) -> Seq2SeqAdapter:
    tokenizer, model = _tiny_tokenizer_and_model()
    config = Config(
        model=ModelConfig(adapter="seq2seq", hf_id="tiny-test-t5"),
        train=train or TrainConfig(epochs=1, batch_size=2, grad_accum_steps=1),
    )
    return Seq2SeqAdapter(config, seed=0, tokenizer=tokenizer, model=model)


class TestSeq2SeqAdapterConformance(AdapterConformanceTests):
    @pytest.fixture
    def adapter_factory(self):
        return _make_tiny_adapter


def test_device_follows_pick_device_not_hardcoded() -> None:
    # Compares against pick_device's own output (rather than a hardcoded device name) so this
    # passes on any machine, while still catching a regression to a hardcoded "cpu": on a
    # machine where pick_device resolves to something else (e.g. this MPS-equipped Mac), a
    # hardcoded adapter.device would disagree with it.
    from labari.utils.device import pick_device

    tokenizer, model = _tiny_tokenizer_and_model()
    config = Config(model=ModelConfig(adapter="seq2seq", hf_id="tiny-test-t5"))
    adapter = Seq2SeqAdapter(config, seed=0, tokenizer=tokenizer, model=model)
    assert adapter.device == torch.device(pick_device(config))


def test_num_parameters_is_positive() -> None:
    assert _make_tiny_adapter().num_parameters() > 0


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


def test_fit_reduces_loss_on_a_trivially_repeated_dataset() -> None:
    train = _repeated_frame(8)

    short_run = _make_tiny_adapter(
        train=TrainConfig(epochs=1, batch_size=4, grad_accum_steps=1, learning_rate=1e-2)
    )
    short_run.fit(train)
    first_epoch_loss = short_run.training_log[0]["loss"]

    long_run = _make_tiny_adapter(
        train=TrainConfig(epochs=6, batch_size=4, grad_accum_steps=1, learning_rate=1e-2)
    )
    long_run.fit(train)
    assert long_run.training_log[-1]["loss"] < first_epoch_loss


def test_fit_with_dev_records_a_monitoring_only_dev_loss() -> None:
    adapter = _make_tiny_adapter(train=TrainConfig(epochs=1, batch_size=2, grad_accum_steps=1))
    train = _repeated_frame(4)
    dev = _repeated_frame(2)
    adapter.fit(train, dev=dev)
    assert "dev_loss" in adapter.training_log[0]
    assert adapter.training_log[0]["dev_loss"] >= 0


def test_fit_without_dev_has_no_dev_loss() -> None:
    adapter = _make_tiny_adapter(train=TrainConfig(epochs=1, batch_size=2, grad_accum_steps=1))
    adapter.fit(_repeated_frame(4))
    assert "dev_loss" not in adapter.training_log[0]
