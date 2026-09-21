"""The post-processing layer (SPEC.md section 8): tune fits parameters on dev signals and dev
truth; apply turns any split's signals plus those parameters into predictions, using no
labels. Pure Python -- never touches a model, only the cached signals (SPEC.md 4.3 rule 3).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from labari.config import Config, PostConfig
from labari.constants import HEADLINE_COLUMN, LABELS, LANGUAGE_COLUMN
from labari.metrics.rouge import rouge_l_corpus
from labari.tasks.headline import (
    build_headline,
    clean_headline,
    compute_length_bounds,
    filter_degenerate,
    strip_task_prefix,
)
from labari.tasks.mbr import select_mbr
from labari.tasks.topic import cross_fit_topic_bias, fit_topic_bias


def _mean_rouge(headlines: Sequence[str], truth: Sequence[str], tokenizer: str) -> float:
    scores = rouge_l_corpus(list(headlines), list(truth), tokenizer)
    return sum(scores) / len(scores) if scores else 0.0


def _score_all_tokenizers(
    headlines: Sequence[str], truth: Sequence[str], tokenizers: Sequence[str]
) -> dict[str, float]:
    return {tokenizer: _mean_rouge(headlines, truth, tokenizer) for tokenizer in tokenizers}


def _improves_under_both(candidate: dict[str, float], baseline: dict[str, float]) -> bool:
    return all(candidate[tokenizer] >= baseline[tokenizer] for tokenizer in baseline)


def tune_post_params(
    dev_languages: Sequence[str],
    dev_topic_scores: np.ndarray,
    dev_headline_candidates: Sequence[Sequence[str]],
    dev_true_labels: Sequence[str],
    dev_true_headlines: Sequence[str],
    train: pd.DataFrame,
    config: Config,
) -> dict[str, Any]:
    """Fit post-processing parameters on dev (SPEC.md 8.4): the class-bias vector (guarded by
    cross-fitting), per-language headline length bounds (from train headlines), and the
    headline pipeline options, chosen by a sequential ablation -- raw top-1, then cleaned,
    then filtered, then MBR, then truncated -- keeping each step only if it improves ROUGE-L
    under every configured tokenizer. Returns the JSON-serialisable `post_params.json` payload
    (also includes the ablation table and the cross-fitting report).
    """
    topic_cfg = config.post.topic
    headline_cfg = config.post.headline
    tokenizers = config.eval.rouge_tokenizers

    # --- topic bias, guarded by cross-fitting ---
    guard_report = cross_fit_topic_bias(
        dev_topic_scores,
        dev_true_labels,
        cv_folds=topic_cfg.cv_folds,
        min_fold_wins=topic_cfg.min_fold_wins,
        seed=config.seed,
        grid_limit=topic_cfg.grid_limit,
        grid_step=topic_cfg.grid_step,
        passes=topic_cfg.passes,
        shrink=topic_cfg.shrink,
    )
    bias_enabled = topic_cfg.bias_enabled and guard_report["enabled"]
    if bias_enabled:
        bias = fit_topic_bias(
            dev_topic_scores,
            dev_true_labels,
            grid_limit=topic_cfg.grid_limit,
            grid_step=topic_cfg.grid_step,
            passes=topic_cfg.passes,
            shrink=topic_cfg.shrink,
        )
    else:
        bias = np.zeros(len(LABELS))

    # --- per-language headline length bounds, from train headlines ---
    length_bounds: dict[str, tuple[int, int]] = {}
    for language, group in train.groupby(LANGUAGE_COLUMN):
        headlines = list(group[HEADLINE_COLUMN])
        if headlines:
            length_bounds[str(language)] = compute_length_bounds(
                headlines, headline_cfg.length_quantiles
            )
    default_bounds = compute_length_bounds(
        list(train[HEADLINE_COLUMN]), headline_cfg.length_quantiles
    )

    def bounds_for(language: str) -> tuple[int, int]:
        return length_bounds.get(language, default_bounds)

    # --- headline ablation: raw top-1 -> cleaned -> filtered -> MBR -> truncated ---
    ablation: list[dict[str, Any]] = []

    def clean_one(candidate: str) -> str:
        cleaned = strip_task_prefix(candidate) if headline_cfg.strip_task_prefix else candidate
        return clean_headline(cleaned, unicode_form=headline_cfg.unicode_form)

    raw_top1 = [candidates[0] if candidates else "" for candidates in dev_headline_candidates]
    raw_scores = _score_all_tokenizers(raw_top1, dev_true_headlines, tokenizers)
    ablation.append({"stage": "raw_top1", "rouge_l": raw_scores})

    cleaned_top1 = [clean_one(c) for c in raw_top1]
    cleaned_scores = _score_all_tokenizers(cleaned_top1, dev_true_headlines, tokenizers)
    ablation.append({"stage": "cleaned", "rouge_l": cleaned_scores})
    if _improves_under_both(cleaned_scores, raw_scores):
        current, current_scores = cleaned_top1, cleaned_scores
    else:
        current, current_scores = raw_top1, raw_scores

    cleaned_candidate_lists = [[clean_one(c) for c in row] for row in dev_headline_candidates]
    filtered_top1 = []
    for language, candidates in zip(dev_languages, cleaned_candidate_lists, strict=True):
        min_words, max_words = bounds_for(language)
        pool = filter_degenerate(candidates, min_words, max_words)
        filtered_top1.append(pool[0] if pool else "")
    filtered_scores = _score_all_tokenizers(filtered_top1, dev_true_headlines, tokenizers)
    ablation.append({"stage": "filtered", "rouge_l": filtered_scores})
    use_filter = _improves_under_both(filtered_scores, current_scores)
    if use_filter:
        current, current_scores = filtered_top1, filtered_scores

    mbr_result = []
    for language, candidates in zip(dev_languages, cleaned_candidate_lists, strict=True):
        min_words, max_words = bounds_for(language)
        pool = filter_degenerate(candidates, min_words, max_words) if use_filter else candidates
        if len(pool) >= 2:
            mbr_result.append(select_mbr(pool, tokenizer=headline_cfg.mbr.tokenizer))
        else:
            mbr_result.append(pool[0] if pool else "")
    mbr_scores = _score_all_tokenizers(mbr_result, dev_true_headlines, tokenizers)
    ablation.append(
        {"stage": "mbr", "tokenizer": headline_cfg.mbr.tokenizer, "rouge_l": mbr_scores}
    )
    use_mbr = _improves_under_both(mbr_scores, current_scores)
    if use_mbr:
        current, current_scores = mbr_result, mbr_scores

    truncate_candidate = default_bounds[1]
    truncated = [" ".join(h.split()[:truncate_candidate]) for h in current]
    truncated_scores = _score_all_tokenizers(truncated, dev_true_headlines, tokenizers)
    ablation.append(
        {"stage": "truncated", "truncate_words": truncate_candidate, "rouge_l": truncated_scores}
    )
    use_truncation = _improves_under_both(truncated_scores, current_scores)
    truncate_words = truncate_candidate if use_truncation else None

    return {
        "topic_bias": bias.tolist(),
        "topic_bias_enabled": bias_enabled,
        "topic_bias_guard": guard_report,
        "length_bounds": {language: list(bounds) for language, bounds in length_bounds.items()},
        "default_length_bounds": list(default_bounds),
        "headline_options": {
            "strip_task_prefix": headline_cfg.strip_task_prefix,
            "drop_degenerate": use_filter,
            "use_mbr": use_mbr,
            "mbr_tokenizer": headline_cfg.mbr.tokenizer,
            "truncate_words": truncate_words,
            "unicode_form": headline_cfg.unicode_form,
        },
        "ablation": ablation,
    }


def apply_post_params(
    languages: Sequence[str],
    texts: Sequence[str],
    topic_scores: np.ndarray,
    headline_candidates: Sequence[Sequence[str]],
    post_params: dict[str, Any],
    post_config: PostConfig,
) -> tuple[list[str], list[str]]:
    """Turn `topic_scores`/`headline_candidates` for any split into `(topics, headlines)`
    using `post_params` (as produced by `tune_post_params`). Uses no labels: `texts` is the
    article text, needed only for the headline fallback.
    """
    raw_bias = post_params.get("topic_bias")
    bias = np.array(raw_bias, dtype=float) if raw_bias else None
    combined = topic_scores if bias is None else topic_scores + bias
    topics = [LABELS[i] for i in np.argmax(combined, axis=1)]

    options = post_params["headline_options"]
    length_bounds = {
        language: tuple(bounds) for language, bounds in post_params.get("length_bounds", {}).items()
    }
    default_bounds = tuple(post_params.get("default_length_bounds", (1, 10_000)))

    headlines: list[str] = []
    for language, text, candidates in zip(languages, texts, headline_candidates, strict=True):
        min_words, max_words = length_bounds.get(language, default_bounds)
        headline = build_headline(
            candidates,
            text,
            strip_prefix=options["strip_task_prefix"],
            drop_degenerate=options["drop_degenerate"],
            min_words=min_words,
            max_words=max_words,
            use_mbr=options["use_mbr"],
            mbr_tokenizer=options["mbr_tokenizer"],
            truncate_words=options["truncate_words"],
            fallback_min_words=post_config.headline.fallback_min_words,
            fallback_max_words=post_config.headline.fallback_max_words,
            unicode_form=options["unicode_form"],
        )
        headlines.append(headline)
    return topics, headlines
