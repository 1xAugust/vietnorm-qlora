"""Token-level ERR and correction-event metrics (docs/err_spec.md, spec version 2).

Project conventions: not proven equivalent to the unpublished ViLexNorm evaluator.
"""
from __future__ import annotations

import unicodedata
from collections.abc import Iterator

from .evaluation import validate_records

METHOD = "ERR theo công thức ViLexNorm, token Levenshtein theo quy ước dự án"
SPEC_VERSION = "2"

Tokens = list[str]
# (kind, source_start, source_end, replacement token or None for a deletion)
Event = tuple[str, int, int, str | None]
State = tuple[int, int, int]


def tokenize_metric(text: str) -> Tokens:
    """Split NFC text on whitespace; unrelated to the Qwen tokenizer."""
    if not isinstance(text, str):
        raise ValueError(f"Expected str, got {type(text).__name__}")
    return unicodedata.normalize("NFC", text).split()


def _distance_table(a: Tokens, b: Tokens) -> list[list[int]]:
    """Unit-cost Levenshtein distances between all prefixes of a and b."""
    table = [list(range(len(b) + 1))]
    for i, token in enumerate(a, 1):
        previous, row = table[-1], [i]
        for j, other in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (token != other)))
        table.append(row)
    return table


def token_distance(a: Tokens, b: Tokens) -> int:
    """Token Levenshtein distance with unit costs."""
    return _distance_table(a, b)[-1][-1]


class _OptimalAlignments:
    """Nodes and edges lying on at least one minimum-cost alignment of a and b."""

    def __init__(self, a: Tokens, b: Tokens) -> None:
        self.a, self.b = a, b
        self._forward = _distance_table(a, b)
        self._backward = _distance_table(a[::-1], b[::-1])
        self.distance = self._forward[-1][-1]

    def _remaining(self, i: int, j: int) -> int:
        return self._backward[len(self.a) - i][len(self.b) - j]

    def nodes(self, i: int) -> list[int]:
        """Positions j in b such that (i, j) is on an optimal alignment."""
        return [
            j
            for j in range(len(self.b) + 1)
            if self._forward[i][j] + self._remaining(i, j) == self.distance
        ]

    def has_edge(self, i: int, j: int, di: int, dj: int) -> bool:
        if i + di > len(self.a) or j + dj > len(self.b):
            return False
        cost = int(self.a[i] != self.b[j]) if di and dj else 1
        return self._forward[i][j] + cost + self._remaining(i + di, j + dj) == self.distance


def _moves(
    gold: _OptimalAlignments, pred: _OptimalAlignments, state: State
) -> Iterator[tuple[State, Event | None]]:
    """Yield legal moves in the tie-breaking order of spec section 4.3."""
    i, j, k = state
    if i < len(gold.a):
        for dj, dk in ((1, 1), (1, 0), (0, 1), (0, 0)):
            if gold.has_edge(i, j, 1, dj) and pred.has_edge(i, k, 1, dk):
                event: Event | None = None
                if dj and dk and gold.b[j] == pred.b[k] != gold.a[i]:
                    event = ("sub", i, i + 1, gold.b[j])
                elif not dj and not dk:
                    event = ("del", i, i + 1, None)
                yield (i + 1, j + dj, k + dk), event
    gold_insert, pred_insert = gold.has_edge(i, j, 0, 1), pred.has_edge(i, k, 0, 1)
    if gold_insert and pred_insert and gold.b[j] == pred.b[k]:
        yield (i, j + 1, k + 1), ("ins", i, i, gold.b[j])
    if gold_insert:
        yield (i, j + 1, k), None
    if pred_insert:
        yield (i, j, k + 1), None


def _match(gold: _OptimalAlignments, pred: _OptimalAlignments) -> list[Event]:
    end: State = (len(gold.a), len(gold.b), len(pred.b))
    # Every move increases the state lexicographically, so this order is bottom-up.
    best: dict[State, int] = {}
    choice: dict[State, tuple[State, Event | None]] = {}
    for i in range(len(gold.a), -1, -1):
        pred_nodes = pred.nodes(i)[::-1]
        for j in reversed(gold.nodes(i)):
            for k in pred_nodes:
                state = (i, j, k)
                if state == end:
                    best[state] = 0
                    continue
                for target, event in _moves(gold, pred, state):
                    score = best[target] + (event is not None)
                    if score > best.get(state, -1):  # strict: first move wins ties
                        best[state] = score
                        choice[state] = (target, event)

    events: list[Event] = []
    state = (0, 0, 0)
    while state != end:
        state, event = choice[state]
        if event is not None:
            events.append(event)
    return events


def match_correction_events(source: Tokens, gold: Tokens, pred: Tokens) -> list[Event]:
    """Return the deterministic maximum set of edits shared by S->G and S->P."""
    return _match(_OptimalAlignments(source, gold), _OptimalAlignments(source, pred))


def _ratio(numerator: int, denominator: int, status: str) -> tuple[float | None, str]:
    return (numerator / denominator, "defined") if denominator else (None, status)


def evaluate_normalization(
    records: list[dict[str, str]],
) -> dict[str, int | float | str | None]:
    """Micro-averaged ERR and correction-event metrics; undefined ratios are None."""
    validate_records(records)
    gold_tokens = d_base = d_sys = d_pred = tp = exact = clean = clean_kept = 0
    for row in records:
        source = tokenize_metric(row["original"])
        gold = tokenize_metric(row["normalized"])
        pred = tokenize_metric(row["prediction"])
        to_gold, to_pred = _OptimalAlignments(source, gold), _OptimalAlignments(source, pred)
        system = token_distance(pred, gold)
        gold_tokens += len(gold)
        d_base += to_gold.distance
        d_sys += system
        d_pred += to_pred.distance
        tp += len(_match(to_gold, to_pred))
        exact += system == 0
        clean += to_gold.distance == 0
        clean_kept += to_gold.distance == 0 and system == 0

    zero = "zero_denominator_clean" if d_sys == 0 else "zero_denominator_degraded"
    err, err_status = _ratio(d_base - d_sys, d_base, zero)
    ter_base, ter_status = _ratio(d_base, gold_tokens, "undefined_no_gold_tokens")
    ter_sys, _ = _ratio(d_sys, gold_tokens, "undefined_no_gold_tokens")
    precision, precision_status = _ratio(tp, d_pred, "undefined_no_predictions")
    recall, recall_status = _ratio(tp, d_base, "undefined_no_targets")
    kept, kept_status = _ratio(clean_kept, clean, "undefined_no_clean_sentences")
    return {
        "method": METHOD,
        "spec_version": SPEC_VERSION,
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
        "clean_preservation_rate": kept,
        "clean_preservation_status": kept_status,
    }
