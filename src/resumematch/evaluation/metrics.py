"""Evaluation metrics for retrieval and for the claim checks.

Retrieval uses graded relevance labels written by the team (see
eval/README.md): 2 = the posting fits the resume's role and level,
1 = a related role or a partial fit, 0 = unrelated.

Claims use one label per claim the model proposed: 1 if the claim is
correct (a "shown" claim really is shown by the resume and asked for by
the posting; a "not found" claim is asked for by the posting and not
shown by the resume), 0 if not.
"""

import math
from dataclasses import dataclass


def precision_at_k(grades: list[int], k: int, threshold: int = 1) -> float:
    """Share of the top k results with grade >= threshold. Fewer than k
    results count the missing ones as not relevant."""
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(g >= threshold for g in grades[:k]) / k


def dcg(grades: list[int]) -> float:
    """Discounted cumulative gain with exponential gain (2^grade - 1)."""
    return sum((2 ** g - 1) / math.log2(rank + 2) for rank, g in enumerate(grades))


def ndcg_at_k(ranked: list[int], pool: list[int], k: int) -> float:
    """nDCG@k of a ranking. `ranked` holds the grades of the returned
    results in order; `pool` holds every labeled grade for this query
    (all postings any run returned for it), which gives the ideal order.
    A query with no relevant posting in the pool scores 0."""
    ideal = dcg(sorted(pool, reverse=True)[:k])
    return dcg(ranked[:k]) / ideal if ideal > 0 else 0.0


@dataclass
class ClaimScores:
    proposed: int            # claims the model proposed (passed or rejected)
    passed: int              # claims that passed every check and are shown
    correct: int             # proposed claims labeled correct
    passed_correct: int      # shown claims labeled correct
    rejected_correct: int    # correct claims the checks rejected

    @property
    def model_precision(self) -> float | None:
        """Correct share of what the model proposed, before the checks."""
        return self.correct / self.proposed if self.proposed else None

    @property
    def shown_precision(self) -> float | None:
        """Correct share of what the user sees, after the checks."""
        return self.passed_correct / self.passed if self.passed else None

    @property
    def check_recall(self) -> float | None:
        """Share of the model's correct claims that the checks let through."""
        return self.passed_correct / self.correct if self.correct else None


def claim_scores(rows: list[tuple[bool, int]]) -> ClaimScores:
    """rows: (passed the checks, label 0 or 1) for every labeled claim."""
    for _passed, label in rows:
        if label not in (0, 1):
            raise ValueError(f"claim labels must be 0 or 1, got {label!r}")
    passed_correct = sum(1 for passed, label in rows if passed and label)
    correct = sum(label for _, label in rows)
    return ClaimScores(
        proposed=len(rows), passed=sum(1 for passed, _ in rows if passed), correct=correct,
        passed_correct=passed_correct, rejected_correct=correct - passed_correct,
    )
