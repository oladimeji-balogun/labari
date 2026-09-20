import json
from pathlib import Path

import pandas as pd
import pytest

from labari.constants import TEST_COLUMNS, TRAIN_DEV_COLUMNS
from labari.data.audit import audit_splits, format_audit, tokenizer_roundtrip_report
from labari.data.loading import Splits, read_split
from labari.data.synthetic import write_synthetic_dataset


def _synthetic_splits(tmp_path: Path) -> Splits:
    write_synthetic_dataset(tmp_path, seed=0, sizes={"train": 16, "dev": 8, "test": 8})
    return Splits(
        train=read_split(tmp_path / "train.csv", TRAIN_DEV_COLUMNS),
        dev=read_split(tmp_path / "dev.csv", TRAIN_DEV_COLUMNS),
        test=read_split(tmp_path / "test.csv", TEST_COLUMNS),
    )


def test_audit_report_is_json_serialisable(tmp_path: Path) -> None:
    report = audit_splits(_synthetic_splits(tmp_path))
    json.dumps(report)


def test_audit_report_has_per_language_stats_for_each_split(tmp_path: Path) -> None:
    report = audit_splits(_synthetic_splits(tmp_path))
    for split_name in ("train", "dev", "test"):
        languages = report["splits"][split_name]["languages"]
        assert set(languages) == {"hausa", "igbo", "pidgin", "yoruba"}


def test_label_counts_present_for_train_and_dev_but_not_test(tmp_path: Path) -> None:
    report = audit_splits(_synthetic_splits(tmp_path))
    hausa_train = report["splits"]["train"]["languages"]["hausa"]
    hausa_test = report["splits"]["test"]["languages"]["hausa"]
    assert "label_counts" in hausa_train
    assert "label_counts" not in hausa_test
    assert "headline_lead_overlap_share" in hausa_train
    assert "headline_lead_overlap_share" not in hausa_test


def test_duplicate_texts_are_detected() -> None:
    train = pd.DataFrame(
        {
            "id": ["a1", "a2", "a3"],
            "language": ["hausa", "hausa", "hausa"],
            "text": ["same text", "same text", "different text"],
            "headline": ["h1", "h2", "h3"],
            "label": ["business", "sports", "health"],
        }
    )
    empty = train.iloc[0:0]
    report = audit_splits(Splits(train=train, dev=empty, test=empty[["id", "language", "text"]]))
    assert report["duplicates"]["within"]["train"] == 2


def test_format_audit_produces_readable_text(tmp_path: Path) -> None:
    report = audit_splits(_synthetic_splits(tmp_path))
    text = format_audit(report)
    assert "== train" in text
    assert "== duplicates ==" in text
    assert "== unicode NFC share ==" in text


def test_tokenizer_roundtrip_report_finds_lost_characters_with_ascii_only_tokenizer() -> None:
    texts = ["hello world", "café news", "plain ascii text"]

    def encode(text: str) -> str:
        return text.encode("ascii", errors="ignore").decode("ascii")

    def decode(encoded: str) -> str:
        return encoded

    report = tokenizer_roundtrip_report(texts, encode, decode)
    assert report["n"] == 3
    assert report["changed_share"] == pytest.approx(1 / 3)
    lost_chars = dict(report["most_lost_characters"])
    assert "é" in lost_chars
    assert len(report["examples"]) >= 1
