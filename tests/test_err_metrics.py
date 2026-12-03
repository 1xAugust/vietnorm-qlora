"""Production ERR metrics against the approved vectors and independent oracles."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from tests.err_reference import match_correction_events as reference_match
from tests.test_err_spec_vectors import _oracle_tp
from vietnorm_qlora.cli import main
from vietnorm_qlora.err_metrics import (
    METHOD,
    evaluate_normalization,
    match_correction_events,
    token_distance,
    tokenize_metric,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = json.loads((ROOT / "tests/fixtures/err_test_vectors.json").read_text(encoding="utf-8"))
VECTORS = {vector["vector_id"]: vector for vector in FIXTURES["vectors"]}


def _row(vector: dict) -> dict[str, str]:
    return {
        "original": vector["source_text"],
        "normalized": vector["gold_text"],
        "prediction": vector["prediction_text"],
    }


def _assert_expected(result: dict, expected: dict) -> None:
    assert result.keys() == expected.keys() | {"method", "spec_version"}
    assert result["method"] == METHOD
    assert result["spec_version"] == FIXTURES["spec_version"]
    for key, value in expected.items():
        if isinstance(value, float):
            assert result[key] == pytest.approx(value, abs=5e-7), key
        else:
            assert result[key] == value and type(result[key]) is type(value), key


@pytest.mark.parametrize("vector", VECTORS.values(), ids=VECTORS)
def test_approved_vector(vector: dict) -> None:
    tokens = [tokenize_metric(text) for text in _row(vector).values()]
    assert tokens == [vector[f"{name}_tokens"] for name in ("source", "gold", "prediction")]
    assert [list(event) for event in match_correction_events(*tokens)] == vector["matched_events"]
    _assert_expected(evaluate_normalization([_row(vector)]), vector["expected"])


@pytest.mark.parametrize(
    "corpus", FIXTURES["corpora"], ids=[c["corpus_id"] for c in FIXTURES["corpora"]]
)
def test_approved_corpus(corpus: dict) -> None:
    rows = [_row(VECTORS[member]) for member in corpus["members"]]
    _assert_expected(evaluate_normalization(rows), corpus["expected"])
    assert evaluate_normalization(rows) == evaluate_normalization(rows[::-1])


def test_identity_has_zero_err_whenever_defined() -> None:
    for vector in VECTORS.values():
        row = _row(vector) | {"prediction": vector["source_text"]}
        result = evaluate_normalization([row])
        assert result["err"] == (0 if result["d_baseline"] else None)
        assert result["tp"] == result["fp"] == 0


def test_matching_agrees_with_independent_oracles() -> None:
    rng = random.Random(7)
    for size, rounds in ((4, 300), (9, 300)):
        for _ in range(rounds):
            source, gold, pred = (
                [rng.choice("abc") for _ in range(rng.randint(0, size))] for _ in "123"
            )
            events = match_correction_events(source, gold, pred)
            # Same witness as the reference, and TP from exhaustive enumeration.
            assert events == reference_match(source, gold, pred)
            if size == 4:
                assert len(events) == _oracle_tp(source, gold, pred), (source, gold, pred)


def test_tie_break_prefers_gold_diagonal_before_prediction_diagonal() -> None:
    # Spec 4.3 steps 2 and 3: swapping them selects another maximum witness here.
    source, gold, pred = map(list, ("aaabcb", "abcac", "ccbb"))
    expected = [
        ("sub", 2, 3, "c"),
    ]
    assert match_correction_events(source, gold, pred) == expected


def test_very_long_sentences_do_not_recurse() -> None:
    source = [f"w{i % 7}" for i in range(1000)]
    gold = [f"n{i}" if i % 5 == 0 else token for i, token in enumerate(source)]
    assert len(match_correction_events(source, gold, gold)) == token_distance(source, gold) == 200


def test_rejects_empty_corpus_and_invalid_rows() -> None:
    with pytest.raises(ValueError):
        evaluate_normalization([])
    with pytest.raises(ValueError):
        evaluate_normalization([{"original": "a", "normalized": "b"}])
    with pytest.raises(ValueError):
        evaluate_normalization(
            [{"original": "a", "normalized": None, "prediction": "a"}]  # type: ignore[dict-item]
        )
    with pytest.raises(ValueError):
        tokenize_metric(None)  # type: ignore[arg-type]


def _run_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str], rows: list[dict]) -> dict:
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    main(["evaluate", "--file", str(path)])
    return json.loads(capsys.readouterr().out)


def test_cli_keeps_existing_metrics_and_adds_err(tmp_path, capsys) -> None:
    rows = [_row(VECTORS["V02_positive"]), _row(VECTORS["V09_clean_degraded"])]
    output = _run_cli(tmp_path, capsys, rows)
    err_metrics = output.pop("err_metrics")
    assert output.keys() == {"count", "exact_match", "cer", "change_rate"}
    assert err_metrics == evaluate_normalization(rows)


def test_cli_writes_null_for_undefined_err(tmp_path, capsys) -> None:
    err_metrics = _run_cli(tmp_path, capsys, [_row(VECTORS["V07_clean_kept"])])["err_metrics"]
    assert err_metrics["err"] is None
    assert err_metrics["err_status"] == "zero_denominator_clean"
