import json

import numpy as np
import pandas as pd

from labari.config import Config, PostConfig
from labari.constants import LABELS
from labari.postprocess import apply_post_params, tune_post_params


def _post_params(**headline_overrides) -> dict:
    options = {
        "strip_task_prefix": True,
        "drop_degenerate": True,
        "use_mbr": False,
        "mbr_tokenizer": "unicode_word",
        "truncate_words": None,
        "unicode_form": None,
    }
    options.update(headline_overrides)
    return {
        "topic_bias": [0.0] * len(LABELS),
        "length_bounds": {},
        "default_length_bounds": [1, 20],
        "headline_options": options,
    }


# --- apply_post_params -----------------------------------------------------------------


def test_apply_topic_output_always_in_labels() -> None:
    scores = np.random.default_rng(0).normal(size=(5, len(LABELS)))
    topics, _ = apply_post_params(
        languages=["hau"] * 5,
        texts=["some article text"] * 5,
        topic_scores=scores,
        headline_candidates=[["a headline"]] * 5,
        post_params=_post_params(),
        post_config=PostConfig(),
    )
    assert all(t in LABELS for t in topics)


def test_apply_zero_bias_equals_plain_argmax() -> None:
    scores = np.array([[1.0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1.0]])
    topics, _ = apply_post_params(
        languages=["hau", "yor"],
        texts=["a", "b"],
        topic_scores=scores,
        headline_candidates=[["h1"], ["h2"]],
        post_params=_post_params(),
        post_config=PostConfig(),
    )
    assert topics == [LABELS[0], LABELS[-1]]


def test_apply_nonzero_bias_changes_the_decision() -> None:
    scores = np.array([[1.0, 0, 0, 0, 0, 0.5, 0]])  # business (1.0) beats sports (0.5)
    bias = [0.0] * len(LABELS)
    bias[LABELS.index("business")] = -0.75  # flips the winner to sports
    params = _post_params()
    params["topic_bias"] = bias
    topics, _ = apply_post_params(
        languages=["hau"],
        texts=["a"],
        topic_scores=scores,
        headline_candidates=[["h1"]],
        post_params=params,
        post_config=PostConfig(),
    )
    assert topics == ["sports"]


def test_apply_headline_never_empty() -> None:
    scores = np.zeros((2, len(LABELS)))
    topics, headlines = apply_post_params(
        languages=["hau", "yor"],
        texts=["Farmers report a bumper harvest this season across the region.", ""],
        topic_scores=scores,
        headline_candidates=[["", "the the the the"], [""]],
        post_params=_post_params(),
        post_config=PostConfig(),
    )
    assert all(h != "" for h in headlines)


def test_apply_is_deterministic() -> None:
    scores = np.random.default_rng(1).normal(size=(4, len(LABELS)))
    candidates = [["headline one", "headline two"]] * 4
    params = _post_params(use_mbr=True)
    first = apply_post_params(["hau"] * 4, ["text"] * 4, scores, candidates, params, PostConfig())
    second = apply_post_params(["hau"] * 4, ["text"] * 4, scores, candidates, params, PostConfig())
    assert first == second


def test_apply_uses_per_language_length_bounds() -> None:
    params = _post_params()
    params["length_bounds"] = {"hau": [1, 2]}
    scores = np.zeros((1, len(LABELS)))
    _, headlines = apply_post_params(
        languages=["hau"],
        texts=["Government launches new programme today across the country for everyone."],
        topic_scores=scores,
        # First candidate blank, second exceeds hau's 2-word bound: both dropped (the "keep
        # the top-ranked candidate" rescue only applies when the first one is non-empty).
        headline_candidates=[["", "a very long headline with way too many words in it here"]],
        post_params=params,
        post_config=PostConfig(),
    )
    assert headlines[0].startswith("Government launches")


# --- tune_post_params --------------------------------------------------------------------


def _biased_topic_scores(n: int) -> np.ndarray:
    scores = np.zeros((n, len(LABELS)))
    scores[:, LABELS.index("business")] = 1.0
    scores[:, LABELS.index("sports")] = 0.5
    return scores


def test_tune_fixes_a_synthetic_systematic_topic_skew() -> None:
    n = 40
    dev_languages = ["hau"] * n
    dev_topic_scores = _biased_topic_scores(n)
    dev_true_labels = ["sports"] * n
    dev_true_headlines = ["market news today"] * n
    dev_candidates = [["market news today"]] * n
    train = pd.DataFrame({"language": ["hau"] * 10, "headline": ["market news today"] * 10})

    post_params = tune_post_params(
        dev_languages,
        dev_topic_scores,
        dev_candidates,
        dev_true_labels,
        dev_true_headlines,
        train,
        Config(),
    )

    assert post_params["topic_bias_enabled"] is True
    bias = np.array(post_params["topic_bias"])
    fixed_topics = [LABELS[i] for i in np.argmax(dev_topic_scores + bias, axis=1)]
    assert fixed_topics == dev_true_labels


def test_tune_disables_bias_when_the_gain_is_noise() -> None:
    n = 40
    rng = np.random.default_rng(0)
    dev_languages = ["hau"] * n
    dev_topic_scores = rng.normal(size=(n, len(LABELS)))
    dev_true_labels = [LABELS[i % len(LABELS)] for i in range(n)]
    dev_true_headlines = ["some headline"] * n
    dev_candidates = [["some headline"]] * n
    train = pd.DataFrame({"language": ["hau"] * 10, "headline": ["some headline"] * 10})

    post_params = tune_post_params(
        dev_languages,
        dev_topic_scores,
        dev_candidates,
        dev_true_labels,
        dev_true_headlines,
        train,
        Config(),
    )

    assert post_params["topic_bias_enabled"] is False
    assert post_params["topic_bias"] == [0.0] * len(LABELS)


def test_tune_ablation_has_five_stages_in_order_and_cleaning_helps() -> None:
    n = 4
    dev_languages = ["hau"] * n
    dev_topic_scores = np.zeros((n, len(LABELS)))
    dev_true_labels = ["business"] * n
    dev_true_headlines = ["market grows fast"] * n
    dev_candidates = [["headline hau: market grows fast"]] * n
    train = pd.DataFrame({"language": ["hau"] * 5, "headline": ["market grows fast"] * 5})
    config = Config()

    post_params = tune_post_params(
        dev_languages,
        dev_topic_scores,
        dev_candidates,
        dev_true_labels,
        dev_true_headlines,
        train,
        config,
    )

    stages = [entry["stage"] for entry in post_params["ablation"]]
    assert stages == ["raw_top1", "cleaned", "filtered", "mbr", "truncated"]
    primary = config.eval.rouge_tokenizers[0]
    assert (
        post_params["ablation"][1]["rouge_l"][primary]
        > post_params["ablation"][0]["rouge_l"][primary]
    )


def test_tune_computes_length_bounds_per_language() -> None:
    train = pd.DataFrame(
        {
            "language": ["hau"] * 50 + ["yor"] * 50,
            "headline": [" ".join(["w"] * n) for n in (list(range(1, 51)) * 2)],
        }
    )
    post_params = tune_post_params(
        ["hau", "yor"],
        np.zeros((2, len(LABELS))),
        [["a"], ["b"]],
        ["business", "sports"],
        ["a", "b"],
        train,
        Config(),
    )
    assert "hau" in post_params["length_bounds"]
    assert "yor" in post_params["length_bounds"]


def test_tune_post_params_is_json_serialisable() -> None:
    n = 4
    train = pd.DataFrame({"language": ["hau"] * 5, "headline": ["a headline"] * 5})
    post_params = tune_post_params(
        ["hau"] * n,
        np.zeros((n, len(LABELS))),
        [["a headline"]] * n,
        ["business"] * n,
        ["a headline"] * n,
        train,
        Config(),
    )
    json.dumps(post_params)


def test_end_to_end_apply_on_synthetic_signals() -> None:
    dev_languages = ["hau", "hau", "ibo", "ibo", "yor", "yor"]
    dev_topic_scores = np.eye(len(LABELS))[list(range(6))]
    dev_true_labels = [LABELS[i] for i in range(6)]
    dev_true_headlines = [f"headline {i}" for i in range(6)]
    dev_candidates = [[f"headline hau: headline {i}"] for i in range(6)]
    train = pd.DataFrame({"language": dev_languages, "headline": dev_true_headlines})
    config = Config()

    post_params = tune_post_params(
        dev_languages,
        dev_topic_scores,
        dev_candidates,
        dev_true_labels,
        dev_true_headlines,
        train,
        config,
    )
    topics, headlines = apply_post_params(
        dev_languages,
        ["some article text"] * 6,
        dev_topic_scores,
        dev_candidates,
        post_params,
        config.post,
    )
    assert all(t in LABELS for t in topics)
    assert all(h != "" for h in headlines)
