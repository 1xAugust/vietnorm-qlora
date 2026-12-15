"""Check the ERR specification, its JSON fixtures and its result tables against each other."""

from __future__ import annotations

import itertools
import json
import random
import unicodedata
from fractions import Fraction
from pathlib import Path

import pytest

from tests.err_reference import (
    Event,
    Tokens,
    evaluate,
    match_correction_events,
    token_distance,
    tokenize_metric,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = json.loads((ROOT / "tests/fixtures/err_test_vectors.json").read_text(encoding="utf-8"))
SPEC = (ROOT / "docs/err_spec.md").read_text(encoding="utf-8")
VECTORS = {vector["vector_id"]: vector for vector in FIXTURES["vectors"]}
CORPORA = {corpus["corpus_id"]: corpus for corpus in FIXTURES["corpora"]}


def _texts(vector: dict) -> tuple[str, str, str]:
    return vector["source_text"], vector["gold_text"], vector["prediction_text"]


def _assert_expected(actual: dict, expected: dict) -> None:
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, float):
            assert actual[key] == pytest.approx(value, abs=5e-7), key
        else:
            assert actual[key] == value and type(actual[key]) is type(value), key


def _all_optimal_scripts(a: Tokens, b: Tokens) -> list[list[Event]]:
    """Independent oracle: enumerate every alignment, then keep the cheapest ones."""

    def walk(i: int, j: int) -> list[list[Event]]:
        if i == len(a) and j == len(b):
            return [[]]
        found: list[list[Event]] = []
        if i < len(a) and j < len(b):
            step: list[Event] = [] if a[i] == b[j] else [("sub", i, i + 1, b[j])]
            found += [step + rest for rest in walk(i + 1, j + 1)]
        if i < len(a):
            found += [[("del", i, i + 1, None), *rest] for rest in walk(i + 1, j)]
        if j < len(b):
            found += [[("ins", i, i, b[j]), *rest] for rest in walk(i, j + 1)]
        return found

    scripts = walk(0, 0)
    cheapest = min(map(len, scripts))
    return [script for script in scripts if len(script) == cheapest]


def _lcs(x: list[Event], y: list[Event]) -> int:
    row = [0] * (len(y) + 1)
    for item in x:
        previous = row[:]
        for j, other in enumerate(y):
            row[j + 1] = previous[j] + 1 if item == other else max(previous[j + 1], row[j])
    return row[-1]


def _oracle_tp(source: Tokens, gold: Tokens, pred: Tokens) -> int:
    pairs = itertools.product(
        _all_optimal_scripts(source, gold), _all_optimal_scripts(source, pred)
    )
    return max(_lcs(x, y) for x, y in pairs)


@pytest.mark.parametrize("vector", VECTORS.values(), ids=VECTORS)
def test_vector_expected_values(vector: dict) -> None:
    source, gold, pred = map(tokenize_metric, _texts(vector))
    assert source == vector["source_tokens"]
    assert gold == vector["gold_tokens"]
    assert pred == vector["prediction_tokens"]
    _assert_expected(evaluate([_texts(vector)]), vector["expected"])
    witness = [list(event) for event in match_correction_events(source, gold, pred)]
    assert witness == vector["matched_events"]
    assert len(witness) == vector["expected"]["tp"]


@pytest.mark.parametrize("corpus", CORPORA.values(), ids=CORPORA)
def test_corpus_expected_values(corpus: dict) -> None:
    records = [_texts(VECTORS[member]) for member in corpus["members"]]
    _assert_expected(evaluate(records), corpus["expected"])
    _assert_expected(evaluate(records[::-1]), corpus["expected"])


def test_fixture_ids_are_unique() -> None:
    assert len(VECTORS) == len(FIXTURES["vectors"])
    assert len(CORPORA) == len(FIXTURES["corpora"])


def _cell(value: float | int | None) -> str:
    if value is None:
        return "null"
    return f"{value:.6f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


def test_spec_tables_match_fixtures() -> None:
    rows = {}
    for line in SPEC.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        name = cells[0].strip("`")
        if len(cells) == 8 and (name in VECTORS or name in CORPORA):
            assert name not in rows
            rows[name] = cells[1:]
    assert rows.keys() == VECTORS.keys() | CORPORA.keys()
    for name, cells in rows.items():
        e = (VECTORS.get(name) or CORPORA[name])["expected"]
        assert cells == [
            *(_cell(e[key]) for key in ("d_baseline", "d_system", "gold_tokens", "err")),
            f"{e['tp']}/{e['fp']}/{e['fn']}",
            _cell(e["correction_event_precision"]),
            _cell(e["correction_event_recall"]),
        ], name


def test_tokenizer_unifies_nfd_but_keeps_compatibility_characters() -> None:
    text = "tiếng việt"
    decomposed = unicodedata.normalize("NFD", text)
    assert decomposed != text
    assert tokenize_metric(decomposed) == tokenize_metric(text)
    # The NFD fixture must really be stored decomposed.
    assert VECTORS["V18_nfd_equals_nfc"]["source_text"] == decomposed
    assert tokenize_metric("x² ① ½ … ﬁ Ａ") == ["x²", "①", "½", "…", "ﬁ", "Ａ"]
    assert tokenize_metric(" a b\t\nc ") == ["a", "b", "c"]
    assert tokenize_metric("hòa") != tokenize_metric("hoà")


def test_err_equals_paper_formula_with_raw_accuracy() -> None:
    for vector in VECTORS.values():
        source, gold, pred = map(tokenize_metric, _texts(vector))
        d_base, d_sys = token_distance(source, gold), token_distance(pred, gold)
        if not gold or not d_base:
            continue
        acc_base, acc_sys = (1 - Fraction(d, len(gold)) for d in (d_base, d_sys))
        paper = (acc_sys - acc_base) / (1 - acc_base)
        assert paper == Fraction(d_base - d_sys, d_base)
        assert float(paper) == pytest.approx(vector["expected"]["err"], abs=5e-7)


def test_unclipped_err_separates_overgeneration() -> None:
    mild = VECTORS["V14_overgeneration_6"]["expected"]
    severe = VECTORS["V15_overgeneration_12"]["expected"]
    assert severe["err"] < mild["err"]
    assert severe["bounded_accuracy_system"] == mild["bounded_accuracy_system"] == 0.0
    assert mild["ter_system"] > 1


def test_corpus_err_is_micro_not_mean_of_sentences() -> None:
    corpus = CORPORA["C01_mixed_lengths"]
    sentence = [VECTORS[member]["expected"]["err"] for member in corpus["members"]]
    assert corpus["expected"]["err"] != pytest.approx(sum(sentence) / len(sentence), abs=1e-3)


def test_empty_corpus_and_non_string_are_rejected() -> None:
    with pytest.raises(ValueError):
        evaluate([])
    with pytest.raises(ValueError):
        evaluate([("a", None, "a")])  # type: ignore[list-item]


def test_matching_agrees_with_exhaustive_oracle_and_invariants() -> None:
    rng = random.Random(6)
    for _ in range(400):
        source, gold, pred = ([rng.choice("abc") for _ in range(rng.randint(0, 4))] for _ in "123")
        tp = len(match_correction_events(source, gold, pred))
        assert tp == _oracle_tp(source, gold, pred), (source, gold, pred)
        d_gold, d_pred = token_distance(source, gold), token_distance(source, pred)
        assert 0 <= tp <= min(d_gold, d_pred)
        # Swapping gold and prediction swaps FP and FN but keeps TP.
        assert tp == len(match_correction_events(source, pred, gold))
        # Unshared edits are enough to turn the prediction into gold.
        assert token_distance(pred, gold) <= d_gold + d_pred - 2 * tp
        assert len(match_correction_events(source, gold, gold)) == d_gold
        assert match_correction_events(source, gold, source) == []


def test_long_sentence_is_tractable_and_fully_credited() -> None:
    source = [f"w{i % 7}" for i in range(120)]
    gold = [f"n{i}" if i % 5 == 0 else token for i, token in enumerate(source)]
    events = match_correction_events(source, gold, gold)
    assert len(events) == token_distance(source, gold)
