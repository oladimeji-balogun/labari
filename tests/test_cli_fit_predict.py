"""`labari fit`/`predict`: exercised against a tiny, offline T5 model by monkeypatching
`transformers.AutoTokenizer`/`AutoModelForSeq2SeqLM` so no network access or real backbone is
needed, matching how the model tests avoid downloads (SPEC.md 7.5).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from labari.cli.main import main  # noqa: E402
from labari.data.synthetic import write_synthetic_dataset  # noqa: E402


def _tiny_tokenizer():
    from transformers import ByT5Tokenizer

    return ByT5Tokenizer()


def _tiny_model():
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
    torch.manual_seed(0)  # deterministic init, every call, across separate CLI invocations
    return T5ForConditionalGeneration(config)


@pytest.fixture(autouse=True)
def _patch_tiny_seq2seq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _tiny_tokenizer()
    )
    monkeypatch.setattr(
        transformers.AutoModelForSeq2SeqLM, "from_pretrained", lambda *a, **k: _tiny_model()
    )


def _base_args(data_dir: Path, runs_dir: Path, run_name: str) -> list[str]:
    return [
        "configs/base.yaml",
        f"data.data_dir={data_dir}",
        "model.adapter=seq2seq",
        "model.hf_id=tiny/test-backbone",
        "train.epochs=1",
        "train.batch_size=2",
        "train.grad_accum_steps=1",
        f"runs_dir={runs_dir}",
        f"run_name={run_name}",
    ]


def test_fit_writes_checkpoint_and_training_log(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0, sizes={"train": 8, "dev": 4, "test": 4})
    runs_dir = tmp_path / "runs"

    exit_code = main(["fit", *_base_args(data_dir, runs_dir, "fit_test")])
    assert exit_code == 0

    run_dir = next(runs_dir.iterdir())
    assert (run_dir / "checkpoint" / "model.pt").is_file()
    training_log = json.loads((run_dir / "training_log.json").read_text())
    assert len(training_log) == 1
    assert "dev_loss" in training_log[0]


def test_predict_without_checkpoint_trains_then_writes_signals(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0, sizes={"train": 8, "dev": 4, "test": 4})
    runs_dir = tmp_path / "runs"

    exit_code = main(["predict", *_base_args(data_dir, runs_dir, "predict_test")])
    assert exit_code == 0

    run_dir = next(runs_dir.iterdir())
    signals_dir = run_dir / "signals"
    assert (signals_dir / "dev_ids.json").is_file()
    assert (signals_dir / "dev_topic_scores.npy").is_file()
    assert (signals_dir / "dev_headlines.jsonl").is_file()
    assert (signals_dir / "test_ids.json").is_file()
    meta = json.loads((signals_dir / "meta.json").read_text())
    assert meta["backbone_id"] == "tiny/test-backbone"
    assert meta["num_parameters"] > 0


def test_predict_with_checkpoint_path_skips_retraining(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0, sizes={"train": 8, "dev": 4, "test": 4})
    runs_dir = tmp_path / "runs"

    fit_exit_code = main(["fit", *_base_args(data_dir, runs_dir, "fit_first")])
    assert fit_exit_code == 0
    fit_run_dir = next(runs_dir.iterdir())
    checkpoint_path = fit_run_dir / "checkpoint"

    predict_exit_code = main(
        [
            "predict",
            *_base_args(data_dir, runs_dir, "predict_from_checkpoint"),
            f"model.checkpoint_path={checkpoint_path}",
            "train.epochs=999",  # would be very slow if this were actually used to retrain
        ]
    )
    assert predict_exit_code == 0
    predict_run_dirs = [d for d in runs_dir.iterdir() if d.name.endswith("predict_from_checkpoint")]
    assert len(predict_run_dirs) == 1
    assert (predict_run_dirs[0] / "signals" / "meta.json").is_file()
