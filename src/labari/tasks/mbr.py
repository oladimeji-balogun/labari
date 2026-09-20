"""Minimum Bayes Risk (MBR) candidate selection: pick the candidate most similar to the
others, so duplicates among the candidates act as votes.
"""

from __future__ import annotations

from collections.abc import Sequence

from labari.metrics.rouge import rouge_l_f1


def select_mbr(candidates: Sequence[str], tokenizer: str = "unicode_word") -> str:
    """Return the member of `candidates` with the highest mean ROUGE-L F1 against the others.
    Blank candidates never win and never count as an "other" for scoring, unless every
    candidate is blank, in which case the first one is returned. Ties go to the earliest
    candidate (highest beam rank). Order-invariant except for that tie-break. Raises
    `ValueError` for an empty list.
    """
    if not candidates:
        raise ValueError("candidates must not be empty")
    if len(candidates) == 1:
        return candidates[0]

    non_blank = [i for i, c in enumerate(candidates) if c.strip()]
    if not non_blank:
        return candidates[0]
    if len(non_blank) == 1:
        return candidates[non_blank[0]]

    best_index = non_blank[0]
    best_score = -1.0
    for i in non_blank:
        others = [candidates[j] for j in non_blank if j != i]
        mean_score = sum(
            rouge_l_f1(candidates[i], other, tokenizer=tokenizer) for other in others
        ) / len(others)
        if mean_score > best_score:
            best_score = mean_score
            best_index = i
    return candidates[best_index]
