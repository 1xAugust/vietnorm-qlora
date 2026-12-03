"""Token-level ERR and correction-event metrics (docs/err_spec.md, spec version 2).

Project conventions: not proven equivalent to the unpublished ViLexNorm evaluator.
"""
from __future__ import annotations

import unicodedata
from array import array
from dataclasses import dataclass

from .evaluation import validate_records

METHOD = "ERR theo công thức ViLexNorm, token Levenshtein theo quy ước dự án"
SPEC_VERSION = "2"
ON_LIMIT_MODES = ("status", "error")

Tokens = list[str]
# (kind, source_start, source_end, replacement token or None for a deletion)
Event = tuple[str, int, int, str | None]

# Move codes in the tie-breaking order of spec section 4.3.
_BOTH_DIAGONAL, _GOLD_DIAGONAL, _PRED_DIAGONAL, _BOTH_DELETE = range(4)
_BOTH_INSERT, _GOLD_INSERT, _PRED_INSERT = range(4, 7)
_STEPS = ((1, 1, 1), (1, 1, 0), (1, 0, 1), (1, 0, 0), (0, 1, 1), (0, 1, 0), (0, 0, 1))


@dataclass(frozen=True)
class MatchLimits:
    """Per-sentence resource limits for correction-event matching; None disables a limit.

    ``max_table_cells`` bounds the four prefix/suffix distance tables and is checked before
    they are allocated. ``max_states`` bounds the (i, j, k) states and is checked before
    the matching DP starts.
    """

    max_table_cells: int | None = 8_000_000
    max_states: int | None = 5_000_000

    def __post_init__(self) -> None:
        for name in ("max_table_cells", "max_states"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")


DEFAULT_LIMITS = MatchLimits()


class MatchLimitError(RuntimeError):
    """Correction-event matching would exceed a configured resource limit."""

    def __init__(
        self, resource: str, required: int, limit: int, record_index: int | None = None
    ) -> None:
        self.resource, self.required, self.limit = resource, required, limit
        self.record_index = record_index
        where = "" if record_index is None else f"Row {record_index}: "
        super().__init__(
            f"{where}correction-event matching needs {resource}={required}, limit is {limit}"
        )


def tokenize_metric(text: str) -> Tokens:
    """Split NFC text on whitespace; unrelated to the Qwen tokenizer."""
    if not isinstance(text, str):
        raise ValueError(f"Expected str, got {type(text).__name__}")
    return unicodedata.normalize("NFC", text).split()


def token_distance(a: Tokens, b: Tokens) -> int:
    """Token Levenshtein distance with unit costs, in memory linear in the shorter input."""
    start, end_a, end_b = 0, len(a), len(b)
    while start < min(end_a, end_b) and a[start] == b[start]:
        start += 1
    while end_a > start and end_b > start and a[end_a - 1] == b[end_b - 1]:
        end_a, end_b = end_a - 1, end_b - 1
    a, b = a[start:end_a], b[start:end_b]
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, token in enumerate(a, 1):
        row = [i]
        for j, other in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (token != other)))
        previous = row
    return previous[-1]


def _distance_table(a: Tokens, b: Tokens) -> list[array]:
    """Unit-cost Levenshtein distances between all prefixes of a and b."""
    table = [array("i", range(len(b) + 1))]
    for i, token in enumerate(a, 1):
        previous, row = table[-1], [i]
        for j, other in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (token != other)))
        table.append(array("i", row))
    return table


class _OptimalAlignments:
    """Nodes and edges lying on at least one minimum-cost alignment of a and b."""

    def __init__(self, a: Tokens, b: Tokens) -> None:
        self.a, self.b = a, b
        self._forward = _distance_table(a, b)
        self._backward = _distance_table(a[::-1], b[::-1])
        self.distance = self._forward[-1][-1]

    def nodes(self, i: int) -> list[int]:
        """Positions j in b such that (i, j) is on an optimal alignment, ascending."""
        pairs = zip(self._forward[i], reversed(self._backward[len(self.a) - i]))
        total = self.distance
        return [j for j, (done, left) in enumerate(pairs) if done + left == total]

    def edges(self, i: int) -> list[tuple[int, bool, bool, bool]]:
        """Nodes of layer i with their optimal (diagonal, delete, insert) edges."""
        m, total = len(self.b), self.distance
        forward, rest = self._forward[i], self._backward[len(self.a) - i]
        below = self._backward[len(self.a) - i - 1] if i < len(self.a) else None
        result = []
        for j in self.nodes(i):
            cost = forward[j]
            diagonal = delete = False
            if below is not None:
                delete = cost + 1 + below[m - j] == total
                diagonal = (
                    j < m and cost + (self.a[i] != self.b[j]) + below[m - j - 1] == total
                )
            insert = j < m and cost + 1 + rest[m - j - 1] == total
            result.append((j, diagonal, delete, insert))
        return result


def _events_at(graph: _OptimalAlignments, i: int) -> set[tuple[str, str | None]]:
    """Every event at source position i found on some optimal alignment."""
    found: set[tuple[str, str | None]] = set()
    for j, diagonal, delete, insert in graph.edges(i):
        if diagonal and graph.a[i] != graph.b[j]:
            found.add(("sub", graph.b[j]))
        if delete:
            found.add(("del", None))
        if insert:
            found.add(("ins", graph.b[j]))
    return found


def _check(resource: str, required: int, limit: int | None) -> None:
    if limit is not None and required > limit:
        raise MatchLimitError(resource, required, limit)


def _build(
    source: Tokens, gold: Tokens, pred: Tokens, limits: MatchLimits
) -> tuple[_OptimalAlignments, _OptimalAlignments, bool]:
    """Check limits, then return both graphs and whether the matching DP is needed."""
    cells = 2 * (len(source) + 1) * (len(gold) + len(pred) + 2)
    _check("max_table_cells", cells, limits.max_table_cells)
    to_gold, to_pred = _OptimalAlignments(source, gold), _OptimalAlignments(source, pred)
    layers = range(len(source) + 1)
    states = sum(len(to_gold.nodes(i)) * len(to_pred.nodes(i)) for i in layers)
    # Cheaper than a large DP: without a common event TP is 0.
    if states > cells and not any(
        _events_at(to_gold, i) & _events_at(to_pred, i) for i in layers
    ):
        return to_gold, to_pred, False
    _check("max_states", states, limits.max_states)
    return to_gold, to_pred, True


# Per source position: j -> (first pred node, one move code per pred position).
_Trace = list[dict[int, tuple[int, bytearray]]]


def _solve(
    gold: _OptimalAlignments, pred: _OptimalAlignments, trace: _Trace | None = None
) -> int:
    """Maximum number of shared events, keeping only two source layers of scores.

    Every edge of an optimal alignment ends in a node of an optimal alignment, so each
    score that is read below has been written. Scores of other positions stay at 0 unread.
    """
    source, gold_tokens, pred_tokens = gold.a, gold.b, pred.b
    next_scores: dict[int, list[int]] = {}
    next_low = 0
    for i in range(len(source), -1, -1):
        token = source[i] if i < len(source) else None
        pred_layer = pred.edges(i)
        low, width = pred_layer[0][0], pred_layer[-1][0] - pred_layer[0][0] + 1
        pred_layer = [
            (k, *edges, pred_tokens[k] if k < len(pred_tokens) else None)
            for k, *edges in reversed(pred_layer)
        ]
        scores: dict[int, list[int]] = {}
        codes: dict[int, tuple[int, bytearray]] = {}
        for j, g_diagonal, g_delete, g_insert in reversed(gold.edges(i)):
            g_token = gold_tokens[j] if j < len(gold_tokens) else None
            substitutes = g_diagonal and g_token != token
            row, row_codes = [0] * width, bytearray(width)
            diagonal_row = next_scores[j + 1] if g_diagonal else []
            delete_row = next_scores[j] if g_delete else []
            insert_row = scores[j + 1] if g_insert else []
            for k, p_diagonal, p_delete, p_insert, p_token in pred_layer:
                best, code = -1, 0
                if g_diagonal:
                    if p_diagonal:
                        best = diagonal_row[k + 1 - next_low]
                        if substitutes and g_token == p_token:
                            best += 1
                    if p_delete and diagonal_row[k - next_low] > best:
                        best, code = diagonal_row[k - next_low], _GOLD_DIAGONAL
                if g_delete:
                    if p_diagonal and delete_row[k + 1 - next_low] > best:
                        best, code = delete_row[k + 1 - next_low], _PRED_DIAGONAL
                    if p_delete and delete_row[k - next_low] + 1 > best:
                        best, code = delete_row[k - next_low] + 1, _BOTH_DELETE
                if g_insert:
                    if p_insert and g_token == p_token and insert_row[k + 1 - low] + 1 > best:
                        best, code = insert_row[k + 1 - low] + 1, _BOTH_INSERT
                    if insert_row[k - low] > best:
                        best, code = insert_row[k - low], _GOLD_INSERT
                if p_insert and row[k + 1 - low] > best:
                    best, code = row[k + 1 - low], _PRED_INSERT
                # Only the final state (|S|, |G|, |P|) has no outgoing move.
                row[k - low] = max(best, 0)
                row_codes[k - low] = code
            scores[j], codes[j] = row, (low, row_codes)
        next_scores, next_low = scores, low
        if trace is not None:
            trace.append(codes)
    return next_scores[0][0 - next_low]


def _count_matches(
    source: Tokens, gold: Tokens, pred: Tokens, limits: MatchLimits
) -> tuple[int, int, int]:
    """Return (TP, D(S, G), D(S, P)); memory does not grow with the number of layers."""
    if source == gold:
        return 0, 0, token_distance(source, pred)
    if source == pred:
        return 0, token_distance(source, gold), 0
    if gold == pred:
        distance = token_distance(source, gold)
        return distance, distance, distance
    to_gold, to_pred, needed = _build(source, gold, pred, limits)
    return (_solve(to_gold, to_pred) if needed else 0), to_gold.distance, to_pred.distance


def match_correction_events(
    source: Tokens, gold: Tokens, pred: Tokens, limits: MatchLimits = DEFAULT_LIMITS
) -> list[Event]:
    """Return the deterministic maximum set of edits shared by S->G and S->P.

    Raises MatchLimitError instead of exceeding ``limits``.
    """
    if source == gold or source == pred:
        return []
    to_gold, to_pred, needed = _build(source, gold, pred, limits)
    if not needed:
        return []
    trace: _Trace = []
    _solve(to_gold, to_pred, trace)
    trace.reverse()
    events: list[Event] = []
    i = j = k = 0
    while (i, j, k) != (len(source), len(gold), len(pred)):
        low, codes = trace[i][j]
        code = codes[k - low]
        if code == _BOTH_DIAGONAL and gold[j] == pred[k] != source[i]:
            events.append(("sub", i, i + 1, gold[j]))
        elif code == _BOTH_DELETE:
            events.append(("del", i, i + 1, None))
        elif code == _BOTH_INSERT:
            events.append(("ins", i, i, gold[j]))
        di, dj, dk = _STEPS[code]
        i, j, k = i + di, j + dj, k + dk
    return events


def _ratio(numerator: int, denominator: int, status: str) -> tuple[float | None, str]:
    return (numerator / denominator, "defined") if denominator else (None, status)


def evaluate_normalization(
    records: list[dict[str, str]],
    *,
    correction_events: bool = True,
    limits: MatchLimits = DEFAULT_LIMITS,
    on_limit: str = "status",
) -> dict[str, object]:
    """Micro-averaged ERR and correction-event metrics; undefined values are None.

    ERR, TER and the sentence counts always cover every record. Correction-event values
    cover either every record or none: if one record exceeds ``limits`` they are all None
    with status ``resource_limit_exceeded`` (``on_limit="status"``), or MatchLimitError is
    raised (``on_limit="error"``). ``correction_events=False`` skips them entirely.
    """
    if on_limit not in ON_LIMIT_MODES:
        raise ValueError(f"on_limit must be one of {ON_LIMIT_MODES}")
    validate_records(records)
    gold_tokens = d_base = d_sys = d_pred = tp = exact = clean = clean_kept = 0
    over_limit: list[dict[str, int | str]] = []
    for index, row in enumerate(records):
        source = tokenize_metric(row["original"])
        gold = tokenize_metric(row["normalized"])
        pred = tokenize_metric(row["prediction"])
        base: int | None = None
        if correction_events:
            try:
                matched, base, predicted = _count_matches(source, gold, pred, limits)
                tp += matched
                d_pred += predicted
            except MatchLimitError as error:
                if on_limit == "error":
                    raise MatchLimitError(
                        error.resource, error.required, error.limit, index
                    ) from None
                over_limit.append(
                    {
                        "record_index": index,
                        "resource": error.resource,
                        "required": error.required,
                        "limit": error.limit,
                    }
                )
        if base is None:
            base = token_distance(source, gold)
        system = token_distance(pred, gold)
        gold_tokens += len(gold)
        d_base += base
        d_sys += system
        exact += system == 0
        clean += base == 0
        clean_kept += base == 0 and system == 0

    zero = "zero_denominator_clean" if d_sys == 0 else "zero_denominator_degraded"
    err, err_status = _ratio(d_base - d_sys, d_base, zero)
    ter_base, ter_status = _ratio(d_base, gold_tokens, "undefined_no_gold_tokens")
    ter_sys, _ = _ratio(d_sys, gold_tokens, "undefined_no_gold_tokens")
    kept, kept_status = _ratio(clean_kept, clean, "undefined_no_clean_sentences")
    counts: tuple[int | None, int | None, int | None] = (None, None, None)
    precision = recall = None
    if not correction_events or over_limit:
        status = "resource_limit_exceeded" if over_limit else "not_requested"
        precision_status = recall_status = status
    else:
        status = "computed"
        counts = (tp, d_pred - tp, d_base - tp)
        precision, precision_status = _ratio(tp, d_pred, "undefined_no_predictions")
        recall, recall_status = _ratio(tp, d_base, "undefined_no_targets")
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
        "tp": counts[0],
        "fp": counts[1],
        "fn": counts[2],
        "correction_event_precision": precision,
        "correction_event_precision_status": precision_status,
        "correction_event_recall": recall,
        "correction_event_recall_status": recall_status,
        "correction_event_status": status,
        "correction_event_limits": {
            "max_table_cells": limits.max_table_cells,
            "max_states": limits.max_states,
        },
        "correction_event_over_limit": over_limit,
        "token_exact_matches": exact,
        "clean_sentences": clean,
        "clean_preservation_rate": kept,
        "clean_preservation_status": kept_status,
    }
