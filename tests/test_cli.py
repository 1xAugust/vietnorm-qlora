"""Offline CPU unit tests for CLI subcommands and data preparation rules (Issue #2)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import prepare_data
from vietnorm_qlora import cli


def test_cli_baseline_leaves_input_untouched(capsys):
    cli.main(["baseline", "mik ko bt bn oi"])
    out = capsys.readouterr().out.strip()
    assert out == "mik ko bt bn oi"


def test_cli_evaluate_synthetic_examples_with_flags(capsys):
    examples = Path(__file__).resolve().parents[1] / "data" / "examples.jsonl"
    cli.main(["evaluate", "--file", str(examples), "--preservation"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] > 0
    assert "exact_match" in payload
    assert "err_metrics" in payload
    assert "preservation_report" in payload

    cli.main(["evaluate", "--file", str(examples), "--no-correction-events"])
    payload_err_only = json.loads(capsys.readouterr().out)
    assert payload_err_only["err_metrics"]["correction_event_status"] == "not_requested"
    assert payload_err_only["err_metrics"]["correction_event_precision"] is None


def test_cli_evaluate_rejects_bad_jsonl_and_match_limits(tmp_path):
    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        cli.main(["evaluate", "--file", str(bad_json)])

    missing_field = tmp_path / "missing.jsonl"
    missing_field.write_text(
        json.dumps({"original": "a", "normalized": "b"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing string field 'prediction'"):
        cli.main(["evaluate", "--file", str(missing_field)])

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty|no records"):
        cli.main(["evaluate", "--file", str(empty_file)])

    tiny_limit = tmp_path / "limit.jsonl"
    tiny_limit.write_text(
        json.dumps(
            {"original": "a x b y z", "normalized": "c d e f g", "prediction": "h i j k l"},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "evaluate",
                "--file",
                str(tiny_limit),
                "--max-match-cells",
                "4",
                "--max-match-states",
                "1",
                "--on-match-limit",
                "error",
            ]
        )
    assert exc.value.code == 1


def test_cli_help_and_audit_threshold_validation():
    proc = subprocess.run(
        [sys.executable, "-m", "vietnorm_qlora", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "baseline" in proc.stdout
    assert "evaluate" in proc.stdout
    assert "audit" in proc.stdout

    with pytest.raises(SystemExit) as exc:
        cli.main(["audit", "--near-threshold", "1.5"])
    assert exc.value.code == 2


def test_prepare_data_format_example_max_train_and_deterministic_seed(tmp_path, monkeypatch):
    formatted = prepare_data.format_example(
        {"original": "mik ko bt", "normalized": "mình không biết"}
    )
    assert list(formatted.keys()) == ["prompt", "completion"]
    assert formatted["prompt"][0] == {"role": "system", "content": prepare_data.INSTRUCTION}
    assert formatted["prompt"][1] == {"role": "user", "content": "mik ko bt"}
    assert formatted["completion"] == [{"role": "assistant", "content": "mình không biết"}]

    with pytest.raises(SystemExit) as exc:
        prepare_data.main(["--max-train", "-1", "--output-dir", str(tmp_path / "neg")])
    assert exc.value.code == 2

    from tests.test_prepare_data import FakeDataset, install_fake_datasets

    rows = [
        {"original": f"train {i}", "normalized": f"chuẩn {i}", "type": "train"} for i in range(6)
    ] + [
        {"original": "dev câu", "normalized": "dev chuẩn", "type": "dev"},
        {"original": "test bí mật", "normalized": "test chuẩn", "type": "test"},
    ]
    install_fake_datasets(monkeypatch, FakeDataset(rows, resolved_revision="rev-cli-test"))

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    assert (
        prepare_data.main(
            ["--source", "hf", "--max-train", "4", "--seed", "77", "--output-dir", str(out_a)]
        )
        == 0
    )
    assert (
        prepare_data.main(
            ["--source", "hf", "--max-train", "4", "--seed", "77", "--output-dir", str(out_b)]
        )
        == 0
    )
    train_a = (out_a / "train.jsonl").read_bytes()
    assert train_a == (out_b / "train.jsonl").read_bytes()
    train_text = train_a.decode("utf-8")
    assert len(train_text.splitlines()) == 4
    assert "test bí mật" not in train_text
    assert "dev câu" not in train_text
