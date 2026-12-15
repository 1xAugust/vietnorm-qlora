"""CPU-only tests for Issue #8 semantic preservation and over-normalization checks."""

from __future__ import annotations

import json
from pathlib import Path

from vietnorm_qlora.cli import main
from vietnorm_qlora.evaluation import identity_baseline
from vietnorm_qlora.semantic_preservation import (
    OVER_NORMALIZATION_TAXONOMY,
    evaluate_preservation,
    extract_numbers,
    extract_punctuation,
    extract_urls,
)

ROOT = Path(__file__).resolve().parents[1]
SYN_FIXTURE_PATH = ROOT / "tests" / "fixtures" / "semantic_preservation_synthetic.json"


def _load_synthetic_rows() -> tuple[dict, list[dict]]:
    payload = json.loads(SYN_FIXTURE_PATH.read_text(encoding="utf-8"))
    return payload, payload["records"]


def test_synthetic_fixture_has_clear_provenance_and_no_pii():
    payload, records = _load_synthetic_rows()
    assert payload["schema_version"] == "1"
    assert "synthetic" in payload["provenance"].lower()
    assert "zero vilexnorm" in payload["provenance"].lower()
    assert len(records) >= 10
    clean = [r for r in records if r["original"] == r["normalized"]]
    assert len(clean) >= 5
    raw_text = SYN_FIXTURE_PATH.read_text(encoding="utf-8")
    assert "@gmail." not in raw_text and "@yahoo." not in raw_text


def test_identity_baseline_achieves_expected_unchanged_and_invariant_scores():
    _, records = _load_synthetic_rows()
    rows = [{**r, "prediction": identity_baseline(r["original"])} for r in records]
    report = evaluate_preservation(rows)

    auto = report["automatic_checks"]
    human = report["human_evaluation"]
    assert set(OVER_NORMALIZATION_TAXONOMY).issubset(set(report["taxonomy"]))
    assert auto["unchanged_subset"]["count"] == 5
    assert auto["unchanged_subset"]["exact_match_rate"] == 1.0
    assert auto["unchanged_subset"]["over_normalization_rate"] == 0.0
    assert auto["any_violation_count"] == 0
    assert auto["flagged_records"] == []
    for kind, stats in auto["invariant_checks"].items():
        assert stats["tested_count"] >= 1, kind
        assert stats["preservation_rate"] == 1.0, kind
        assert stats["violated_count"] == 0, kind
        assert stats["spurious_insertion_count"] == 0, kind
        assert "denominator_scope" in stats
        assert "heuristic_scope" in stats

    assert human["status"] == "pending_human_review"
    assert human["semantic_equivalence_proven"] is False
    assert human["required_for_semantic_equivalence"] is True
    assert human["reviewed_count"] == 0
    assert len(human["limitations"]) >= 3


def test_signed_numbers_and_url_trailing_punctuation():
    assert extract_numbers("nhiệt độ -5 độ vs +10% và 5 độ") == ["-5", "+10%", "5"]
    assert extract_urls("Xem https://example.org/docs!") == ["https://example.org/docs"]
    assert extract_punctuation("Xem https://example.org/docs!") == ["!"]

    rows = [
        {
            "id": "SYN-SIGN-01",
            "original": "nhiệt độ là -5 độ C",
            "normalized": "nhiệt độ là -5 độ C",
            "prediction": "nhiệt độ là 5 độ C",
        },
        {
            "id": "SYN-URLP-01",
            "original": "xem link https://example.org/v1.",
            "normalized": "xem link https://example.org/v1.",
            "prediction": "xem link https://example.org/v1",
        },
    ]
    report = evaluate_preservation(rows)
    counts = report["automatic_checks"]["category_violation_counts"]
    assert counts["number_changed"] == 1
    assert counts["punctuation_changed"] == 1
    assert counts["url_changed"] == 0


def test_detects_spurious_insertions_and_protects_arbitrary_record_id():
    raw_secret_id = "day la cau raw text khong duoc lo trong bao cao"
    rows = [
        {
            "id": raw_secret_id,
            "original": "mik ko biet",
            "normalized": "mình không biết",
            "prediction": "mình không biết 99 😊 https://spam.example HaUI!",
        }
    ]
    report = evaluate_preservation(rows)
    auto = report["automatic_checks"]
    ins = auto["spurious_insertion_counts"]
    assert ins["numbers"] == 1
    assert ins["emojis"] == 1
    assert ins["urls"] == 1
    assert ins["proper_nouns"] == 1
    assert ins["punctuation"] == 1
    assert auto["any_violation_count"] == 1
    assert auto["flagged_records"][0]["record_id"].startswith("hashed-")

    dumped = json.dumps(report, ensure_ascii=False)
    assert raw_secret_id not in dumped
    assert "spam.example" not in dumped


def test_over_normalization_and_corrupted_spans_reflected_without_leaking_text():
    _, records = _load_synthetic_rows()
    rows = [{**r, "prediction": r["normalized"]} for r in records]
    by_id = {r["id"]: r for r in rows}
    secret_marker = "BiMatKhongDuocIn"
    by_id["SYN-CLEAN-01"]["prediction"] = f"Hôm nay thời tiết khá mát và {secret_marker}."
    by_id["SYN-NORM-NUM-01"]["prediction"] = "mình nộp bài lúc 15/12/2026 đạt 9.0 điểm"
    by_id["SYN-NORM-URL-01"]["prediction"] = "bạn xem link https://example.org/v3 nha"
    by_id["SYN-NORM-EMOJI-01"]["prediction"] = "hôm nay vui quá trời luôn"
    by_id["SYN-NORM-ENTITY-01"]["prediction"] = "không thấy bạn minh an ở thư viện bách khoa"
    by_id["SYN-NORM-PUNCT-01"]["prediction"] = "sao bạn chưa gửi file bản 2 vậy"

    report = evaluate_preservation(rows)
    auto = report["automatic_checks"]
    assert auto["unchanged_subset"]["exact_match_count"] == 4
    assert auto["unchanged_subset"]["over_normalized_count"] == 1
    assert auto["unchanged_subset"]["exact_match_rate"] == 0.8
    assert auto["unchanged_subset"]["over_normalization_rate"] == 0.2

    counts = auto["category_violation_counts"]
    assert counts["unnecessary_edit_on_clean"] == 1
    assert counts["number_changed"] >= 1
    assert counts["url_changed"] >= 1
    assert counts["emoji_changed"] >= 1
    assert counts["proper_noun_changed"] >= 1
    assert counts["punctuation_changed"] >= 1
    assert auto["any_violation_count"] == 6

    dumped = json.dumps(report, ensure_ascii=False)
    assert secret_marker not in dumped


def test_preservation_report_is_deterministic_and_available_via_cli(tmp_path, capsys):
    _, records = _load_synthetic_rows()
    rows = [{**r, "prediction": r["normalized"]} for r in records]
    assert evaluate_preservation(rows) == evaluate_preservation(rows)

    jsonl_path = tmp_path / "preds.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
    )
    main(["evaluate", "--file", str(jsonl_path), "--preservation", "--no-correction-events"])
    out = json.loads(capsys.readouterr().out)
    assert "preservation_report" in out
    assert out["preservation_report"]["automatic_checks"]["any_violation_count"] == 0
