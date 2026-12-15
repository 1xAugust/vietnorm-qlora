"""CPU-only tests for Issue #11 frozen benchmark protocol, strict validation, and Identity Baseline."""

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
    freeze_benchmark_manifest,
    run_identity_baseline,
)

SYNTHETIC_SECRET_TEXT = "BiMatDuLieuTestKhongDuocIn"


@pytest.fixture
def prepared_l4_subsets(tmp_path, monkeypatch):
    rows = [
        {"original": "mik ko bt", "normalized": "mình không biết", "type": "train"},
        {"original": "ban oi giup voi", "normalized": "bạn ơi giúp với", "type": "train"},
        {"original": "bn khoe ko", "normalized": "bạn khỏe không", "type": "train"},
        {"original": "cam on nhieu", "normalized": "cảm ơn nhiều", "type": "train"},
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
    assert (
        prepare_data.main(
            [
                "--source",
                "hf",
                "--audit",
                "--filter-l4",
                "--subset-sizes",
                "1",
                "2",
                "3",
                "--seed",
                "42",
                "--output-dir",
                str(out),
            ]
        )
        == 0
    )
    return out


def test_freeze_benchmark_manifest_exclusive_and_shared_across_subsets(
    prepared_l4_subsets, tmp_path
):
    frozen_path = tmp_path / "frozen" / "benchmark_manifest.json"
    bm_parent = freeze_benchmark_manifest(prepared_l4_subsets, out_path=frozen_path)

    assert bm_parent["schema_version"] == "1"
    assert bm_parent["protocol_version"] == BENCHMARK_PROTOCOL_VERSION
    assert bm_parent["data_manifest"]["audit_policy_version"] == "l4-v1"
    assert bm_parent["data_manifest"]["dataset_revision"] == "fake-rev-p11"
    assert bm_parent["data_manifest"]["dataset_identifier"] == "ngxtnhi/ViLexNorm"
    assert bm_parent["splits"]["test"]["count"] == 2
    assert bm_parent["splits"]["dev"]["count"] == 1
    assert len(bm_parent["splits"]["test"]["sha256"]) == 64
    assert bm_parent["split_governance"]["forbid_test_tuning"] is True
    assert bm_parent["generation_params"]["do_sample"] is False
    assert bm_parent["metric_spec"]["err_metrics"]["paper_compatible"] is False

    # Never overwrite an already frozen benchmark manifest
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        freeze_benchmark_manifest(prepared_l4_subsets, out_path=frozen_path)

    # All nested train subsets share identical parent_manifest_sha256, dev/test hashes, and protocol contract
    for size in ("1", "2", "3"):
        sub_bm = build_benchmark_manifest(prepared_l4_subsets / "subsets" / size)
        assert (
            sub_bm["data_manifest"]["parent_manifest_sha256"]
            == bm_parent["data_manifest"]["parent_manifest_sha256"]
        )
        assert sub_bm["splits"] == bm_parent["splits"]
        assert sub_bm["metric_spec"] == bm_parent["metric_spec"]
        assert sub_bm["generation_params"] == bm_parent["generation_params"]


def test_prediction_validation_rejects_duplicates_wrong_id_and_mismatched_source_or_gold(
    prepared_l4_subsets, tmp_path
):
    frozen_path = tmp_path / "benchmark_manifest.json"
    freeze_benchmark_manifest(prepared_l4_subsets, out_path=frozen_path)

    id_dir = tmp_path / "id_run"
    run_identity_baseline(
        prepared_l4_subsets,
        benchmark_manifest_path=frozen_path,
        output_dir=id_dir,
        split="test",
    )
    valid_lines = [
        json.loads(ln)
        for ln in (id_dir / "identity_predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ref_test = prepared_l4_subsets / "test.jsonl"

    def _eval_lines(rows: list[dict], name: str):
        p = tmp_path / f"{name}.jsonl"
        p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
        return evaluate_predictions_file(
            p, frozen_path, reference_split_path=ref_test, split="test", baseline_name="sys"
        )

    # 1. Duplicate ID (even with exact expected row count == 2!)
    with pytest.raises(BenchmarkProtocolError, match="Duplicate prediction id"):
        _eval_lines([valid_lines[0], valid_lines[0]], "dup_id")

    # 2. Wrong / out-of-split ID (exact count == 2)
    bad_id = [{**valid_lines[0]}, {**valid_lines[1], "id": "test-99999"}]
    with pytest.raises(BenchmarkProtocolError, match="Unexpected prediction id"):
        _eval_lines(bad_id, "wrong_id")

    # 3. Missing ID (fewer rows)
    with pytest.raises(BenchmarkProtocolError, match="Missing 1 prediction id"):
        _eval_lines([valid_lines[0]], "missing_id")

    # 4. Tampered / swapped original (exact count & valid IDs)
    bad_orig = [
        {**valid_lines[0]},
        {**valid_lines[1], "original": valid_lines[0]["original"]},
    ]
    with pytest.raises(BenchmarkProtocolError, match="original text mismatches"):
        _eval_lines(bad_orig, "bad_orig")

    # 5. Tampered / swapped normalized (exact count & valid IDs)
    bad_gold = [
        {**valid_lines[0]},
        {**valid_lines[1], "normalized": valid_lines[0]["normalized"]},
    ]
    with pytest.raises(BenchmarkProtocolError, match="normalized text mismatches"):
        _eval_lines(bad_gold, "bad_gold")

    # 6. Non-string prediction rejected
    bad_type = [{**valid_lines[0], "prediction": 123}, valid_lines[1]]
    with pytest.raises(BenchmarkProtocolError, match="missing required string field 'prediction'"):
        _eval_lines(bad_type, "bad_type")


def test_evaluator_enforces_metric_and_protocol_contract_and_non_overwrite(
    prepared_l4_subsets, tmp_path
):
    frozen_path = tmp_path / "benchmark_manifest.json"
    freeze_benchmark_manifest(prepared_l4_subsets, out_path=frozen_path)
    id_dir = tmp_path / "id_run"
    run_identity_baseline(
        prepared_l4_subsets,
        benchmark_manifest_path=frozen_path,
        output_dir=id_dir,
        split="test",
    )
    preds_path = id_dir / "identity_predictions.jsonl"
    ref_test = prepared_l4_subsets / "test.jsonl"

    # Mutate protocol_version / err_spec / prompt sha / generation params -> evaluator must refuse
    orig_bm = json.loads(frozen_path.read_text(encoding="utf-8"))
    for mut_name, mutator in [
        ("bad_proto", lambda d: d.__setitem__("protocol_version", "v0-old")),
        ("bad_err_ver", lambda d: d["metric_spec"]["err_metrics"].__setitem__("spec_version", "1")),
        (
            "bad_rounding",
            lambda d: d["metric_spec"]["basic_metrics"].__setitem__("rounding_decimals", 4),
        ),
        ("bad_gen", lambda d: d["generation_params"].__setitem__("do_sample", True)),
        (
            "bad_prompt",
            lambda d: d["prompt_contract"].__setitem__("system_instruction_sha256", "0" * 64),
        ),
        ("bad_model", lambda d: d["base_model"].__setitem__("revision", "0" * 40)),
    ]:
        bad_bm = json.loads(json.dumps(orig_bm))
        mutator(bad_bm)
        bad_bm_path = tmp_path / f"{mut_name}.json"
        bad_bm_path.write_text(json.dumps(bad_bm), encoding="utf-8")
        with pytest.raises(BenchmarkProtocolError):
            evaluate_predictions_file(
                preds_path, bad_bm_path, reference_split_path=ref_test, split="test"
            )

    # Non-overwrite guard on identity run & evaluation summary output
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_identity_baseline(
            prepared_l4_subsets,
            benchmark_manifest_path=frozen_path,
            output_dir=id_dir,
            split="test",
        )
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        evaluate_predictions_file(
            preds_path,
            frozen_path,
            reference_split_path=ref_test,
            output_path=id_dir / "identity_summary.json",
            split="test",
        )


def test_identity_baseline_err_zero_deterministic_and_cli_workflow(
    prepared_l4_subsets, tmp_path, capsys
):
    frozen_path = tmp_path / "frozen.json"
    assert (
        cli_script.main(
            ["freeze", "--data-dir", str(prepared_l4_subsets), "--out", str(frozen_path)]
        )
        == 0
    )
    capsys.readouterr()

    out1 = tmp_path / "id_run_1"
    out2 = tmp_path / "id_run_2"
    assert (
        cli_script.main(
            [
                "identity",
                "--data-dir",
                str(prepared_l4_subsets),
                "--benchmark-manifest",
                str(frozen_path),
                "--split",
                "test",
                "--out",
                str(out1),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        cli_script.main(
            [
                "identity",
                "--data-dir",
                str(prepared_l4_subsets),
                "--benchmark-manifest",
                str(frozen_path),
                "--split",
                "test",
                "--out",
                str(out2),
            ]
        )
        == 0
    )
    s2 = json.loads(capsys.readouterr().out)

    assert (out1 / "identity_summary.json").read_bytes() == (
        out2 / "identity_summary.json"
    ).read_bytes()
    assert s2["err_metrics"]["d_baseline"] > 0
    assert s2["err_metrics"]["err"] == 0.0
    assert s2["basic_metrics"]["change_rate"] == 0.0
    assert (
        s2["preservation_report"]["automatic_checks"]["unchanged_subset"]["exact_match_rate"] == 1.0
    )
    assert SYNTHETIC_SECRET_TEXT not in (out1 / "identity_summary.json").read_text(encoding="utf-8")

    # Subset test evaluation using the SAME frozen benchmark_manifest from parent succeeds
    sub1_ref_test = prepared_l4_subsets / "subsets" / "1" / "test.jsonl"
    eval_out = tmp_path / "sub1_eval.json"
    assert (
        cli_script.main(
            [
                "evaluate",
                "--predictions",
                str(out1 / "identity_predictions.jsonl"),
                "--benchmark-manifest",
                str(frozen_path),
                "--reference-split",
                str(sub1_ref_test),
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
    assert eval_out.read_bytes() == (out1 / "identity_summary.json").read_bytes()
