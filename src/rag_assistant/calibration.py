"""Choose retrieval settings on development questions only."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise


@dataclass(frozen=True)
class DevelopmentResult:
    answerable: bool
    expected_document_id: str | None
    expected_location: str | None
    hits: list


def same_place(expected: str | None, found: str) -> bool:
    """Compare pages exactly; accept text lines when the passage contains the expected ones."""
    if expected is None or expected == found:
        return expected == found
    wanted = re.fullmatch(r"lines (\d+)-(\d+)", expected)
    actual = re.fullmatch(r"lines (\d+)-(\d+)", found)
    if wanted is None or actual is None:
        return False
    return int(actual[1]) <= int(wanted[1]) and int(wanted[2]) <= int(actual[2])


def choose_threshold(rows: list[DevelopmentResult]) -> tuple[float, dict]:
    if (
        not rows
        or not any(row.answerable for row in rows)
        or not any(not row.answerable for row in rows)
    ):
        raise ValueError("Need both answerable and absent development questions")
    distances = sorted({hit.distance for row in rows for hit in row.hits})
    if not distances:
        raise ValueError("No retrieved development hits")
    candidates = (
        [distances[0] - 0.000001]
        + [(a + b) / 2 for a, b in pairwise(distances)]
        + [distances[-1] + 0.000001]
    )
    best = None
    for threshold in candidates:
        source_correct = 0
        abstained = 0
        coverage = 0
        for row in rows:
            accepted = [hit for hit in row.hits if hit.distance <= threshold]
            if row.answerable:
                coverage += bool(accepted)
                source_correct += any(
                    hit.document_id == row.expected_document_id
                    and same_place(row.expected_location, hit.location)
                    for hit in accepted
                )
            else:
                abstained += not accepted
        positives = sum(row.answerable for row in rows)
        negatives = len(rows) - positives
        balanced = (source_correct / positives + abstained / negatives) / 2
        score = (balanced, source_correct, abstained, -threshold)
        if best is None or score > best[0]:
            best = (
                score,
                threshold,
                {
                    "source_correct": source_correct,
                    "answerable": positives,
                    "correct_abstention": abstained,
                    "absent": negatives,
                    "answer_coverage": coverage,
                },
            )
    return best[1], best[2]


def calibrate(questions: list[dict], retrieve_for: Callable[[str, int], list]) -> dict:
    """Compare top-k values on development questions and keep the best balanced one."""
    if not questions or any(q.get("split") != "development" for q in questions):
        raise ValueError("Calibration accepts development questions only")
    candidates = []
    for top_k in (3, 5, 8):
        rows = [
            DevelopmentResult(
                q["answerable"],
                q.get("document_id"),
                q.get("location"),
                retrieve_for(q["question"], top_k),
            )
            for q in questions
        ]
        threshold, counts = choose_threshold(rows)
        score = (
            counts["source_correct"] / counts["answerable"]
            + counts["correct_abstention"] / counts["absent"]
        ) / 2
        candidates.append(
            {"top_k": top_k, "max_distance": threshold, "balanced_score": score, **counts}
        )
    chosen = max(
        candidates, key=lambda row: (row["balanced_score"], row["source_correct"], -row["top_k"])
    )
    return {
        "development_questions": len(questions),
        "chosen": chosen,
        "candidates": candidates,
    }
