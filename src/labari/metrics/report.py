"""Merge topic and headline metrics into the competition's scoring formula.

Final = MACRO_F1_WEIGHT * MacroF1 + GEN_SCORE_WEIGHT * GenScore
GenScore = ROUGE_WEIGHT * ROUGE_L_F1 + BERTSCORE_WEIGHT * BERTScore_F1
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from labari.constants import (
    BERTSCORE_WEIGHT,
    GEN_SCORE_WEIGHT,
    HEADLINE_COLUMN,
    LABEL_COLUMN,
    LANGUAGE_COLUMN,
    MACRO_F1_WEIGHT,
    ROUGE_WEIGHT,
)
from labari.metrics.classification import accuracy, language_macro_f1, pooled_macro_f1
from labari.metrics.rouge import rouge_l_corpus

BertscoreFn = Callable[[Sequence[str], Sequence[str]], Sequence[float]]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _gen_score(rouge: float, bertscore: float | None) -> float | None:
    return ROUGE_WEIGHT * rouge + BERTSCORE_WEIGHT * bertscore if bertscore is not None else None


def _final_score(macro_f1: float, gen_score: float | None) -> float | None:
    if gen_score is None:
        return None
    return MACRO_F1_WEIGHT * macro_f1 + GEN_SCORE_WEIGHT * gen_score


def _fmt(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "n/a"


@dataclass(frozen=True)
class ScoreReport:
    """A merged score report. `bertscore`, `gen_score`, and `final_score` are `None` (never an
    invented number) whenever no BERTScore function was supplied to `evaluate_predictions`.
    """

    n: int
    primary_tokenizer: str
    macro_f1: float
    accuracy: float
    rouge_l: dict[str, float]
    bertscore: float | None
    gen_score: float | None
    final_score: float | None
    gen_score_by_tokenizer: dict[str, float | None]
    final_score_by_tokenizer: dict[str, float | None]
    per_language: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-serialisable dict."""
        return asdict(self)

    def to_markdown(self) -> str:
        """Render the pooled row, one row per language, then the per-tokenizer lines. Missing
        BERTScore-derived numbers render as "n/a" rather than a fabricated value.
        """
        header = "| | n | Macro-F1 | Accuracy | ROUGE-L | BERTScore | GenScore | Final |"
        divider = "|---|---|---|---|---|---|---|---|"
        pooled_row = (
            f"| pooled | {self.n} | {_fmt(self.macro_f1)} | {_fmt(self.accuracy)} | "
            f"{_fmt(self.rouge_l.get(self.primary_tokenizer))} | {_fmt(self.bertscore)} | "
            f"{_fmt(self.gen_score)} | {_fmt(self.final_score)} |"
        )
        lines = [header, divider, pooled_row]
        for language, stats in self.per_language.items():
            lines.append(
                f"| {language} | {stats['n']} | {_fmt(stats['macro_f1'])} | "
                f"{_fmt(stats['accuracy'])} | {_fmt(stats['rouge_l'])} | "
                f"{_fmt(stats['bertscore'])} | {_fmt(stats['gen_score'])} | "
                f"{_fmt(stats['final_score'])} |"
            )
        lines.append("")
        rouge_line = ", ".join(f"{tok}={_fmt(v)}" for tok, v in self.rouge_l.items())
        lines.append(f"ROUGE-L by tokenizer: {rouge_line}")
        final_line = ", ".join(
            f"{tok}={_fmt(v)}" for tok, v in self.final_score_by_tokenizer.items()
        )
        lines.append(f"Final by tokenizer: {final_line}")
        return "\n".join(lines)


def evaluate_predictions(
    truth: pd.DataFrame,
    predicted_topics: Sequence[str],
    predicted_headlines: Sequence[str],
    rouge_tokenizers: Sequence[str] = ("rouge_default", "unicode_word"),
    bertscore_fn: BertscoreFn | None = None,
) -> ScoreReport:
    """Score `predicted_topics` and `predicted_headlines` against `truth` (aligned by
    position), which must have `language`, `label`, and `headline` columns. `rouge_tokenizers`
    lists which ROUGE-L tokenizers to report, in order; the first is primary. `bertscore_fn`,
    when given, takes (predictions, references) and returns a per-example F1 list; without it,
    `bertscore`, `gen_score`, and `final_score` (pooled and per-language) are `None`. Raises
    `ValueError` on a length mismatch or an empty `rouge_tokenizers`.
    """
    n = len(truth)
    if len(predicted_topics) != n or len(predicted_headlines) != n:
        raise ValueError(
            f"length mismatch: {n} truth rows, {len(predicted_topics)} topic predictions, "
            f"{len(predicted_headlines)} headline predictions"
        )
    if not rouge_tokenizers:
        raise ValueError("rouge_tokenizers must not be empty")

    primary_tokenizer = rouge_tokenizers[0]
    true_labels = list(truth[LABEL_COLUMN])
    true_headlines = list(truth[HEADLINE_COLUMN])
    languages = list(truth[LANGUAGE_COLUMN])
    predicted_topics = list(predicted_topics)
    predicted_headlines = list(predicted_headlines)

    macro_f1 = pooled_macro_f1(true_labels, predicted_topics)
    acc = accuracy(true_labels, predicted_topics)
    rouge_l = {
        tokenizer: _mean(rouge_l_corpus(predicted_headlines, true_headlines, tokenizer))
        for tokenizer in rouge_tokenizers
    }

    bertscore_per_example: list[float] | None = None
    bertscore_mean: float | None = None
    if bertscore_fn is not None:
        bertscore_per_example = list(bertscore_fn(predicted_headlines, true_headlines))
        bertscore_mean = _mean(bertscore_per_example)

    gen_score_by_tokenizer = {
        tokenizer: _gen_score(rouge_l[tokenizer], bertscore_mean) for tokenizer in rouge_tokenizers
    }
    final_score_by_tokenizer = {
        tokenizer: _final_score(macro_f1, gen_score_by_tokenizer[tokenizer])
        for tokenizer in rouge_tokenizers
    }

    per_language: dict[str, dict[str, Any]] = {}
    for language in sorted(set(languages)):
        idx = [i for i, lang in enumerate(languages) if lang == language]
        lang_true_labels = [true_labels[i] for i in idx]
        lang_pred_topics = [predicted_topics[i] for i in idx]
        lang_true_headlines = [true_headlines[i] for i in idx]
        lang_pred_headlines = [predicted_headlines[i] for i in idx]

        lang_rouge = _mean(
            rouge_l_corpus(lang_pred_headlines, lang_true_headlines, primary_tokenizer)
        )
        lang_bertscore = (
            _mean([bertscore_per_example[i] for i in idx])
            if bertscore_per_example is not None
            else None
        )
        lang_gen_score = _gen_score(lang_rouge, lang_bertscore)
        lang_macro_f1 = language_macro_f1(lang_true_labels, lang_pred_topics)
        per_language[language] = {
            "n": len(idx),
            "macro_f1": lang_macro_f1,
            "accuracy": accuracy(lang_true_labels, lang_pred_topics),
            "rouge_l": lang_rouge,
            "bertscore": lang_bertscore,
            "gen_score": lang_gen_score,
            "final_score": _final_score(lang_macro_f1, lang_gen_score),
        }

    return ScoreReport(
        n=n,
        primary_tokenizer=primary_tokenizer,
        macro_f1=macro_f1,
        accuracy=acc,
        rouge_l=rouge_l,
        bertscore=bertscore_mean,
        gen_score=gen_score_by_tokenizer[primary_tokenizer],
        final_score=final_score_by_tokenizer[primary_tokenizer],
        gen_score_by_tokenizer=gen_score_by_tokenizer,
        final_score_by_tokenizer=final_score_by_tokenizer,
        per_language=per_language,
    )
