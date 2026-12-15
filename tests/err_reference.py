"""Reference arithmetic for docs/err_spec.md. Test-only: NOT the production metric of Issue #7."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterator
from functools import lru_cache

Tokens = list[str]
# (kind, source_start, source_end, replacement token or None for a deletion)
Event = tuple[str, int, int, str | None]


def tokenize_metric(text: str) -> Tokens:
    """Metric tokenizer (Convention 1). Unrelated to the Qwen tokenizer."""
    if not isinstance(text, str):
        raise ValueError(f"Expected str, got {type(text).__name__}")
    return unicodedata.normalize("NFC", text).split()


def distance_table(a: Tokens, b: Tokens) -> list[list[int]]:
    """Return unit-cost Levenshtein distances between every prefix of a and b."""
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            if i == 0 or j == 0:
                table[i][j] = i + j
            else:
                table[i][j] = min(
                    table[i - 1][j - 1] + (a[i - 1] != b[j - 1]),
                    table[i - 1][j] + 1,
                    table[i][j - 1] + 1,
                )
    return table


def token_distance(a: Tokens, b: Tokens) -> int:
    return distance_table(a, b)[-1][-1]


class OptimalEdges:
    """Membership test for edges lying on at least one minimum-cost alignment of a and b."""

    def __init__(self, a: Tokens, b: Tokens) -> None:
        self.a, self.b = a, b
        self.forward = distance_table(a, b)
        self.backward = distance_table(a[::-1], b[::-1])
        self.total = self.forward[-1][-1]

    def has(self, i: int, j: int, di: int, dj: int) -> bool:
        m, n = len(self.a), len(self.b)
        if i + di > m or j + dj > n:
            return False
        cost = int(self.a[i] != self.b[j]) if di and dj else 1
        rest = self.backward[m - i - di][n - j - dj]
        return self.forward[i][j] + cost + rest == self.total


def match_correction_events(source: Tokens, gold: Tokens, pred: Tokens) -> list[Event]:
    """Return the deterministic witness of a maximum set of shared edit operations.

    Maximises over all pairs of optimal alignments (source->gold, source->pred).
    Among maxima the first move in the fixed order yielded by ``moves`` wins.
    """
    to_gold, to_pred = OptimalEdges(source, gold), OptimalEdges(source, pred)

    def moves(i: int, j: int, k: int) -> Iterator[tuple[int, int, int, Event | None]]:
        if i < len(source):
            for dj, dk in ((1, 1), (1, 0), (0, 1), (0, 0)):
                if to_gold.has(i, j, 1, dj) and to_pred.has(i, k, 1, dk):
                    event: Event | None = None
                    if dj and dk and gold[j] == pred[k] != source[i]:
                        event = ("sub", i, i + 1, gold[j])
                    elif not dj and not dk:
                        event = ("del", i, i + 1, None)
                    yield i + 1, j + dj, k + dk, event
        gold_insert, pred_insert = to_gold.has(i, j, 0, 1), to_pred.has(i, k, 0, 1)
        if gold_insert and pred_insert and gold[j] == pred[k]:
            yield i, j + 1, k + 1, ("ins", i, i, gold[j])
        if gold_insert:
            yield i, j + 1, k, None
        if pred_insert:
            yield i, j, k + 1, None

    end = (len(source), len(gold), len(pred))

    @lru_cache(maxsize=None)
    def best(i: int, j: int, k: int) -> int:
        if (i, j, k) == end:
            return 0
        return max(best(a, b, c) + (event is not None) for a, b, c, event in moves(i, j, k))

    events: list[Event] = []
    state = (0, 0, 0)
    while state != end:
        for i, j, k, event in moves(*state):
            if best(i, j, k) + (event is not None) == best(*state):
                if event is not None:
                    events.append(event)
                state = (i, j, k)
                break
    return events


def _ratio(numerator: int, denominator: int, status: str) -> tuple[float | None, str]:
    return (numerator / denominator, "defined") if denominator else (None, status)


def evaluate(records: list[tuple[str, str, str]]) -> dict[str, int | float | str | None]:
    """Evaluate (source, gold, prediction) texts at corpus level (Convention 6)."""
    if not records:
        raise ValueError("Evaluation corpus must not be empty")
    gold_tokens = d_base = d_sys = d_pred = tp = exact = clean = clean_kept = 0
    for record in records:
        source, gold, pred = map(tokenize_metric, record)
        base, system = token_distance(source, gold), token_distance(pred, gold)
        gold_tokens += len(gold)
        d_base += base
        d_sys += system
        d_pred += token_distance(source, pred)
        tp += len(match_correction_events(source, gold, pred))
        exact += system == 0
        clean += base == 0
        clean_kept += base == 0 and system == 0

    zero = "zero_denominator_clean" if d_sys == 0 else "zero_denominator_degraded"
    err, err_status = _ratio(d_base - d_sys, d_base, zero)
    ter_base, ter_status = _ratio(d_base, gold_tokens, "undefined_no_gold_tokens")
    ter_sys, _ = _ratio(d_sys, gold_tokens, "undefined_no_gold_tokens")
    precision, precision_status = _ratio(tp, d_pred, "undefined_no_predictions")
    recall, recall_status = _ratio(tp, d_base, "undefined_no_targets")
    preservation, preservation_status = _ratio(clean_kept, clean, "undefined_no_clean_sentences")
    return {
        "sentences": len(records),
        "gold_tokens": gold_tokens,
        "d_baseline": d_base,
        "d_system": d_sys,
        "err": err,
        "err_status": err_status,
        "ter_baseline": ter_base,
        "ter_system": ter_sys,
        "ter_status": ter_status,
        "bounded_accuracy_baseline": None if ter_base is None else max(0.0, 1 - ter_base),
        "bounded_accuracy_system": None if ter_sys is None else max(0.0, 1 - ter_sys),
        "tp": tp,
        "fp": d_pred - tp,
        "fn": d_base - tp,
        "correction_event_precision": precision,
        "correction_event_precision_status": precision_status,
        "correction_event_recall": recall,
        "correction_event_recall_status": recall_status,
        "token_exact_matches": exact,
        "clean_sentences": clean,
        "clean_preservation_rate": preservation,
        "clean_preservation_status": preservation_status,
    }
