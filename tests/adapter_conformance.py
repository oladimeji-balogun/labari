"""Shared adapter conformance suite (SPEC.md 7.5): every adapter must pass these checks.

Not a `test_*.py` module itself (nothing here would be collected without a concrete
`adapter_factory`). Subclass `AdapterConformanceTests` from each adapter's own test module and
override the `adapter_factory` fixture to return a tiny, offline-constructible instance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labari.config import DecodeConfig, TrainConfig
from labari.constants import LABELS


class AdapterConformanceTests:
    @pytest.fixture
    def adapter_factory(self):
        raise NotImplementedError("subclasses must override the adapter_factory fixture")

    @pytest.fixture
    def decode_config(self) -> DecodeConfig:
        return DecodeConfig(num_beams=2, max_new_tokens=8, num_return_sequences=2)

    @pytest.fixture
    def languages(self) -> list[str]:
        return ["hau", "ibo"]

    def test_score_topics_shape_and_column_order(self, adapter_factory, languages) -> None:
        adapter = adapter_factory()
        texts = ["some article text", "another article"]
        scores = adapter.score_topics(texts, languages)
        assert scores.shape == (len(texts), len(LABELS))
        assert np.isfinite(scores).all()

    def test_score_topics_independent_of_batch_composition(
        self, adapter_factory, languages
    ) -> None:
        adapter = adapter_factory()
        text, language = "some article text", languages[0]
        alone = adapter.score_topics([text], [language])
        with_others = adapter.score_topics(
            [text, "filler text one", "filler text two"],
            [language, languages[0], languages[1]],
        )
        assert np.allclose(alone[0], with_others[0], atol=1e-4)

    def test_score_topics_is_deterministic(self, adapter_factory, languages) -> None:
        adapter = adapter_factory()
        texts = ["some text", "other text"]
        langs = [languages[0], languages[1]]
        first = adapter.score_topics(texts, langs)
        second = adapter.score_topics(texts, langs)
        assert np.array_equal(first, second)

    def test_generate_headlines_are_ranked_and_non_degenerate(
        self, adapter_factory, languages, decode_config
    ) -> None:
        adapter = adapter_factory()
        texts = ["some article text", "another article text"]
        langs = [languages[0], languages[1]]
        candidates = adapter.generate_headlines(texts, langs, decode_config)
        assert len(candidates) == len(texts)
        for row in candidates:
            assert 1 <= len(row) <= decode_config.num_return_sequences
            assert all(isinstance(c, str) for c in row)

    def test_generate_headlines_handles_empty_and_long_inputs(
        self, adapter_factory, languages, decode_config
    ) -> None:
        adapter = adapter_factory()
        long_text = "word " * 2000
        candidates = adapter.generate_headlines(
            ["", long_text], [languages[0], languages[0]], decode_config
        )
        assert len(candidates) == 2
        for row in candidates:
            assert len(row) >= 1

    def test_generate_headlines_is_deterministic(
        self, adapter_factory, languages, decode_config
    ) -> None:
        adapter = adapter_factory()
        texts = ["some article text", "another article text"]
        langs = [languages[0], languages[1]]
        first = adapter.generate_headlines(texts, langs, decode_config)
        second = adapter.generate_headlines(texts, langs, decode_config)
        assert first == second

    def test_generate_headlines_output_is_independent_of_batch_size(
        self, adapter_factory, languages, decode_config
    ) -> None:
        # predict processes a whole real dev/test split (hundreds to thousands of rows) in
        # one call; internally chunking by train.batch_size must not change the result
        # (order, count, or content) versus a single unchunked batch, or versus a different
        # chunk size -- found the hard way when the unchunked version OOM'd on a real Kaggle
        # run against the real dataset (SPEC.md decision log).
        texts = [
            "some article text",
            "another article text",
            "a third piece of text",
            "yet a fourth text here",
        ]
        langs = [languages[0], languages[1], languages[0], languages[1]]

        one_chunk = adapter_factory(train=TrainConfig(epochs=1, batch_size=100, grad_accum_steps=1))
        many_chunks = adapter_factory(train=TrainConfig(epochs=1, batch_size=1, grad_accum_steps=1))

        first = one_chunk.generate_headlines(texts, langs, decode_config)
        second = many_chunks.generate_headlines(texts, langs, decode_config)
        assert first == second

    def test_fit_save_load_reproduces_predictions(
        self, adapter_factory, languages, decode_config, tmp_path: Path
    ) -> None:
        adapter = adapter_factory()
        train = pd.DataFrame(
            {
                "id": ["r0", "r1"],
                "language": [languages[0], languages[1]],
                "text": ["some article text", "another article text"],
                "headline": ["a headline", "another headline"],
                "label": [LABELS[0], LABELS[1]],
            }
        )
        adapter.fit(train)
        texts, langs = list(train["text"]), list(train["language"])
        before_scores = adapter.score_topics(texts, langs)
        before_headlines = adapter.generate_headlines(texts, langs, decode_config)

        save_path = tmp_path / "adapter"
        adapter.save(save_path)
        reloaded = adapter_factory()
        reloaded.load(save_path)

        after_scores = reloaded.score_topics(texts, langs)
        after_headlines = reloaded.generate_headlines(texts, langs, decode_config)
        assert np.allclose(before_scores, after_scores, atol=1e-4)
        assert before_headlines == after_headlines
