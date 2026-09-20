"""Thin, lazily-imported wrapper around the `bert-score` package (optional `eval` extra).

Imported lazily so that modules outside `models/` stay importable without the `eval` extra,
and so unit tests never need it installed.
"""

from __future__ import annotations

from collections.abc import Sequence

_PLACEHOLDER_TOKEN = "[empty]"


def bertscore_f1(
    predictions: Sequence[str],
    references: Sequence[str],
    model_type: str,
    batch_size: int = 32,
    device: str | None = None,
) -> list[float]:
    """Per-example BERTScore F1 between `predictions` and `references`, using `model_type` as
    the scoring backbone (e.g. "xlm-roberta-base"). An empty prediction is replaced by a
    placeholder token first, since the underlying library cannot score an empty string.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"length mismatch: {len(predictions)} predictions vs {len(references)} references"
        )
    if not predictions:
        return []

    import bert_score

    safe_predictions = [p if p.strip() else _PLACEHOLDER_TOKEN for p in predictions]
    _, _, f1 = bert_score.score(
        safe_predictions,
        list(references),
        model_type=model_type,
        batch_size=batch_size,
        device=device,
        verbose=False,
    )
    return [float(v) for v in f1.tolist()]
