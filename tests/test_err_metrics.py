"""Production ERR metrics against the approved vectors and independent oracles."""
from __future__ import annotations

import json
import random
import tracemalloc
from pathlib import Path

import pytest

from tests.err_reference import match_correction_events as reference_match
from tests.test_err_spec_vectors import _oracle_tp
from vietnorm_qlora import err_metrics as module
from vietnorm_qlora.cli import main
from vietnorm_qlora.err_metrics import (
    METHOD,
    MatchLimitError,
    MatchLimits,
    evaluate_normalization,
    match_correction_events,
    token_distance,
    tokenize_metric,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = json.loads((ROOT / "tests/fixtures/err_test_vectors.json").read_text(encoding="utf-8"))
EXTRA_KEYS = {
    "method",
    "spec_version",
    "correction_event_status",
    "correction_event_limits",
    "correction_event_over_limit",
}
VECTORS = {vector["vector_id"]: vector for vector in FIXTURES["vectors"]}


def _row(vector: dict) -> dict[str, str]:
    return {
        "original": vector["source_text"],
        "normalized": vector["gold_text"],
        "prediction": vector["prediction_text"],
    }


def _assert_expected(result: dict, expected: dict) -> None:
    assert result.keys() == expected.keys() | EXTRA_KEYS
    assert result["correction_event_status"] == "computed"
    assert result["correction_event_over_limit"] == []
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


# ERR, TER and sentence counts must not depend on correction-event matching.
EVENT_KEYS = {"tp", "fp", "fn"}
ADVERSE = {"original": "a " * 100, "normalized": "a " * 200, "prediction": "a " * 500}
EASY = {"original": "mik ko", "normalized": "mình không", "prediction": "mình ko"}
TIGHT = MatchLimits(max_states=1000)


def _independent_part(result: dict) -> dict:
    return {
        key: value
        for key, value in result.items()
        if key not in EVENT_KEYS and not key.startswith("correction_event")
    }


def _assert_events_undefined(result: dict, status: str) -> None:
    assert result["correction_event_status"] == status
    for name in ("correction_event_precision", "correction_event_recall"):
        assert result[name] is None
        assert result[f"{name}_status"] == status
    assert all(result[key] is None for key in EVENT_KEYS)


def test_err_only_mode_never_matches_and_keeps_every_other_value(monkeypatch) -> None:
    rows = [_row(vector) for vector in VECTORS.values()]
    full = evaluate_normalization(rows)

    def forbidden(*_args: object) -> None:
        raise AssertionError("matching must not run")

    monkeypatch.setattr(module, "_count_matches", forbidden)
    monkeypatch.setattr(module, "_distance_table", forbidden)
    result = evaluate_normalization(rows, correction_events=False)
    _assert_events_undefined(result, "not_requested")
    assert _independent_part(result) == _independent_part(full)
    assert result["correction_event_over_limit"] == []


def test_limit_status_covers_whole_corpus_and_names_every_record() -> None:
    rows = [EASY, ADVERSE, EASY, ADVERSE]
    result = evaluate_normalization(rows, limits=TIGHT)
    _assert_events_undefined(result, "resource_limit_exceeded")
    over = result["correction_event_over_limit"]
    assert [item["record_index"] for item in over] == [1, 3]
    assert all(item["resource"] == "max_states" for item in over)
    assert all(item["required"] > item["limit"] == 1000 for item in over)
    assert result["correction_event_limits"]["max_states"] == 1000
    assert result["sentences"] == 4
    err_only = evaluate_normalization(rows, correction_events=False)
    assert _independent_part(result) == _independent_part(err_only)
    assert result["err"] == (2 * (100 + 2) - 2 * (300 + 1)) / (2 * (100 + 2))


def test_limit_error_names_first_record() -> None:
    with pytest.raises(MatchLimitError, match="Row 1: .*max_states") as caught:
        evaluate_normalization([EASY, ADVERSE, ADVERSE], limits=TIGHT, on_limit="error")
    assert caught.value.record_index == 1
    assert caught.value.required > caught.value.limit == 1000
    with pytest.raises(MatchLimitError):
        match_correction_events(["a"] * 100, ["a"] * 200, ["a"] * 500, TIGHT)


def test_table_limit_is_checked_before_allocation(monkeypatch) -> None:
    def forbidden(*_args: object) -> None:
        raise AssertionError("table allocated")

    monkeypatch.setattr(module, "_distance_table", forbidden)
    source, gold, pred = ["a"], ["b", "c"], ["d", "e", "f"]
    cells = 2 * (1 + 1) * (2 + 3 + 2)
    with pytest.raises(MatchLimitError, match=f"max_table_cells={cells}"):
        match_correction_events(source, gold, pred, MatchLimits(max_table_cells=cells - 1))
    with pytest.raises(AssertionError, match="table allocated"):
        match_correction_events(source, gold, pred, MatchLimits(max_table_cells=cells))


def test_state_limit_is_checked_before_matching(monkeypatch) -> None:
    def forbidden(*_args: object) -> None:
        raise AssertionError("matching started")

    monkeypatch.setattr(module, "_solve", forbidden)
    tokens = ["a"] * 10, ["a"] * 12, ["a"] * 14
    with pytest.raises(MatchLimitError) as caught:
        match_correction_events(*tokens, MatchLimits(max_states=1))
    required = caught.value.required
    assert required == 11 * 3 * 5
    with pytest.raises(MatchLimitError):
        match_correction_events(*tokens, MatchLimits(max_states=required - 1))
    with pytest.raises(AssertionError, match="matching started"):
        match_correction_events(*tokens, MatchLimits(max_states=required))


def test_trivial_records_need_no_matching_resources() -> None:
    tiny = MatchLimits(1, 1)
    rows = [
        EASY | {"prediction": EASY["original"]},
        EASY | {"prediction": EASY["normalized"]},
        EASY | {"normalized": EASY["original"]},
    ]
    assert evaluate_normalization(rows, limits=tiny)["correction_event_status"] == "computed"
    strict = evaluate_normalization([EASY], limits=tiny)
    assert strict["correction_event_status"] == "resource_limit_exceeded"


def test_no_shared_event_shortcut_is_exact() -> None:
    source, gold, pred = ([f"{name}{i}" for i in range(size)] for name, size in
                          (("a", 20), ("b", 40), ("c", 60)))
    assert match_correction_events(source, gold, pred, MatchLimits(max_states=1)) == []
    # Small inputs never take the shortcut, so the limit applies to them.
    with pytest.raises(MatchLimitError, match="max_states=2"):
        match_correction_events(["a"], ["b"], ["c"], MatchLimits(max_states=1))


def test_adverse_record_is_computed_with_default_limits() -> None:
    result = evaluate_normalization([ADVERSE])
    assert (result["tp"], result["fp"], result["fn"]) == (100, 300, 0)
    tracemalloc.start()
    try:
        evaluate_normalization([ADVERSE | {"prediction": "a " * 300}])
        assert tracemalloc.get_traced_memory()[1] < 20 * 2**20
    finally:
        tracemalloc.stop()


def test_count_and_witness_agree_including_shortcuts() -> None:
    rng = random.Random(23)
    for size in (6, 20):
        for _ in range(200):
            source, gold, pred = (
                [rng.choice("ab") for _ in range(rng.randint(0, size))] for _ in "123"
            )
            counted = module._count_matches(source, gold, pred, MatchLimits(None, None))
            expected = reference_match(source, gold, pred)
            assert counted == (
                len(expected),
                token_distance(source, gold),
                token_distance(source, pred),
            )
            assert match_correction_events(source, gold, pred) == expected


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "10"])
def test_invalid_limits_are_rejected(value: object) -> None:
    for name in ("max_table_cells", "max_states"):
        with pytest.raises(ValueError, match=name):
            MatchLimits(**{name: value})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="on_limit"):
        evaluate_normalization([EASY], on_limit="ignore")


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


def _run_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rows: list[dict], *options: str
) -> dict:
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    main(["evaluate", "--file", str(path), *options])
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


def test_cli_err_only(tmp_path, capsys) -> None:
    output = _run_cli(tmp_path, capsys, [EASY], "--no-correction-events")
    _assert_events_undefined(output["err_metrics"], "not_requested")
    assert output["err_metrics"]["err"] == 0.5
    assert output["count"] == 1


def test_cli_limit_status_warns_on_stderr(tmp_path, capsys) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(EASY), encoding="utf-8")
    main(["evaluate", "--file", str(path), "--max-match-cells", "1"])
    captured = capsys.readouterr()
    result = json.loads(captured.out)["err_metrics"]
    _assert_events_undefined(result, "resource_limit_exceeded")
    assert "1 record(s) exceed" in captured.err


@pytest.mark.parametrize(
    ("options", "code"),
    [
        (["--max-match-states", "1", "--on-match-limit", "error"], 1),
        (["--max-match-states", "0"], 2),
    ],
)
def test_cli_limit_failures_print_no_metrics(tmp_path, capsys, options, code) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(EASY), encoding="utf-8")
    with pytest.raises(SystemExit) as caught:
        main(["evaluate", "--file", str(path), *options])
    captured = capsys.readouterr()
    assert caught.value.code == code
    assert captured.out == "" and "max_states" in captured.err
