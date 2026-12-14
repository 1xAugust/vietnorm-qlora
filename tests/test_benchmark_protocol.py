"""CPU-only tests for Issue #11 frozen benchmark protocol and Identity Baseline."""
from __future__ import annotations

import json

import pytest

from scripts import benchmark_protocol as cli_script
from scripts import prepare_data
from tests.test_prepare_data import FakeDataset, install_fake_datasets
from vietnorm_qlora.benchmark_protocol import (
    BENCHMARK_PROTOCOL_VERSION,
    BenchmarkProtocolError,
    build_benchmark_manifest,
    evaluate_predictions_file,
    run_identity_baseline,
)

SYNTHETIC_SECRET_TEXT = "BiMatDuLieuTestKhongDuocIn"


@pytest.fixture
def prepared_l4_dir(tmp_path, monkeypatch):
    rows = [
        {"original": "mik ko bt", "normalized": "mình không biết", "type": "train"},
        {"original": "ban oi giup voi", "normalized": "bạn ơi giúp với", "type": "train"},
        {"original": "dev câu mẫu riêng", "normalized": "dev câu mẫu riêng", "type": "dev"},
        {
            "original": f"hnay {SYNTHETIC_SECRET_TEXT} dc ko?",
            "normalized": f"hôm nay {SYNTHETIC_SECRET_TEXT} được không?",
            "type": "test",
        },
        {
            "original": "Câu hoàn chỉnh giữ nguyên 100%.",
            "normalized": "Câu hoàn chỉnh giữ nguyên 100%.",
            "type": "test",
        },
    ]
    install_fake_datasets(monkeypatch, FakeDataset(rows, resolved_revision="fake-rev-p11"))
    out = tmp_path / "data"
    assert prepare_data.main(["--source", "hf", "--audit", "--output-dir", str(out)]) == 0
    return out


def test_freeze_benchmark_manifest_locks_test_hash_generation_and_rules(prepared_l4_dir):
    manifest = build_benchmark_manifest(prepared_l4_dir)
    assert manifest["schema_version"] == "1"
    assert manifest["protocol_version"] == BENCHMARK_PROTOCOL_VERSION
    assert manifest["data_manifest"]["audit_policy_version"] == "l4-v1"
    assert manifest["data_manifest"]["dataset_revision"] == "fake-rev-p11"
    assert manifest["data_manifest"]["dataset_identifier"] == "ngxtnhi/ViLexNorm"
    assert manifest["splits"]["test"]["count"] == 2
    assert manifest["splits"]["dev"]["count"] == 1
    assert len(manifest["splits"]["test"]["sha256"]) == 64
    assert manifest["split_governance"]["forbid_test_tuning"] is True
    assert manifest["generation_params"]["do_sample"] is False
    assert manifest["metric_spec"]["err_metrics"]["paper_compatible"] is False
    assert len(manifest["invalidation_rules"]) >= 4


def test_refuses_tampered_test_split_or_failed_audit(prepared_l4_dir):
    test_file = prepared_l4_dir / "test.jsonl"
    original_bytes = test_file.read_bytes()
    test_file.write_bytes(original_bytes + b"\n")
    with pytest.raises(BenchmarkProtocolError, match="SHA-256 mismatch"):
        build_benchmark_manifest(prepared_l4_dir)

    test_file.write_bytes(original_bytes)
    manifest_file = prepared_l4_dir / "manifest.json"
    m = json.loads(manifest_file.read_text(encoding="utf-8"))
    m["data_leakage_audit"]["status"] = "FAIL"
    manifest_file.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(BenchmarkProtocolError, match="audit gate failed"):
        build_benchmark_manifest(prepared_l4_dir)


def test_identity_baseline_err_zero_deterministic_and_no_raw_text(prepared_l4_dir, tmp_path):
    run1_dir = tmp_path / "run1"
    run2_dir = tmp_path / "run2"

    summary1 = run_identity_baseline(prepared_l4_dir, output_dir=run1_dir, split="test")
    summary2 = run_identity_baseline(prepared_l4_dir, output_dir=run2_dir, split="test")

    # Deterministic re-runs with identical inputs produce identical summaries
    assert summary1 == summary2
    assert (run1_dir / "identity_summary.json").read_bytes() == (
        run2_dir / "identity_summary.json"
    ).read_bytes()

    # Identity baseline must have ERR = 0.0 when D_b > 0 and zero change rate
    assert summary1["baseline_name"] == "identity"
    assert summary1["count"] == 2
    assert summary1["basic_metrics"]["change_rate"] == 0.0
    assert summary1["err_metrics"]["d_baseline"] > 0
    assert summary1["err_metrics"]["err"] == 0.0
    assert summary1["err_metrics"]["tp"] == 0
    assert summary1["err_metrics"]["fp"] == 0
    assert (
        summary1["preservation_report"]["automatic_checks"]["unchanged_subset"]["exact_match_rate"]
        == 1.0
    )

    # Summary + benchmark_manifest must NEVER contain raw test text
    raw_summary_text = (run1_dir / "identity_summary.json").read_text(encoding="utf-8")
    raw_bm_text = (run1_dir / "benchmark_manifest.json").read_text(encoding="utf-8")
    assert SYNTHETIC_SECRET_TEXT not in raw_summary_text
    assert SYNTHETIC_SECRET_TEXT not in raw_bm_text

    # Re-evaluating saved predictions JSONL matches the stored summary identically
    reeval = evaluate_predictions_file(
        run1_dir / "identity_predictions.jsonl",
        run1_dir / "benchmark_manifest.json",
        split="test",
        baseline_name="identity",
    )
    assert reeval == summary1


def test_benchmark_protocol_cli_freeze_identity_and_evaluate(prepared_l4_dir, tmp_path, capsys):
    bm_path = tmp_path / "frozen.json"
    assert cli_script.main(["freeze", "--data-dir", str(prepared_l4_dir), "--out", str(bm_path)]) == 0
    capsys.readouterr()
    assert bm_path.is_file()

    out_dir = tmp_path / "id_run"
    assert cli_script.main(
        ["identity", "--data-dir", str(prepared_l4_dir), "--split", "test", "--out", str(out_dir)]
    ) == 0
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary["err_metrics"]["err"] == 0.0

    eval_out = tmp_path / "reeval.json"
    assert (
        cli_script.main(
            [
                "evaluate",
                "--predictions",
                str(out_dir / "identity_predictions.jsonl"),
                "--benchmark-manifest",
                str(out_dir / "benchmark_manifest.json"),
                "--split",
                "test",
                "--baseline-name",
                "identity",
                "--out",
                str(eval_out),
            ]
        )
        == 0
    )
    assert eval_out.read_bytes() == (out_dir / "identity_summary.json").read_bytes()
