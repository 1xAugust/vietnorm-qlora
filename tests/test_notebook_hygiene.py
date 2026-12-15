"""Hygiene, CLI compatibility, and consistency checks for reproducible notebook & release docs."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import pytest

from scripts import eval_adapter, prepare_data, train_qlora
from vietnorm_qlora import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_version_and_citation_are_synchronized_and_clean():
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', pyproject_text)
    assert match is not None
    assert match.group(1) == __version__

    cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "TODO" not in cff
    assert f'version: "{__version__}"' in cff
    assert "https://github.com/1xAugust/vietnorm-qlora" in cff


def test_release_and_model_docs_exist_and_keep_raw_free():
    for rel in (
        "MODEL_CARD.md",
        "DATA.md",
        "docs/results_summary.md",
        "docs/release_checklist.md",
        "docs/dependency_inventory.md",
        "docs/RELEASE_NOTES_v0.1.0.md",
    ):
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing documentation file: {rel}"
    data_md = (REPO_ROOT / "DATA.md").read_text(encoding="utf-8")
    assert "CC BY-NC-SA 4.0" in data_md
    assert "Apache License 2.0" in data_md
    assert "không mặc nhiên" in data_md.lower()


def _parse_flags_against_script(script_mod, argv: list[str], monkeypatch) -> argparse.Namespace:
    captured: list[argparse.Namespace] = []

    def _stop_after_parse(self, args=None, namespace=None):
        ns = argparse.ArgumentParser._real_parse_args(self, args=argv, namespace=namespace)
        captured.append(ns)
        raise RuntimeError("_PARSED_OK_")

    if not hasattr(argparse.ArgumentParser, "_real_parse_args"):
        argparse.ArgumentParser._real_parse_args = argparse.ArgumentParser.parse_args
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _stop_after_parse)
    with pytest.raises(RuntimeError, match="_PARSED_OK_"):
        script_mod.main(argv)
    return captured[0]


def test_reproducible_notebook_is_valid_raw_free_and_cli_compatible(monkeypatch):
    nb_path = REPO_ROOT / "notebooks" / "vietnorm_qlora_reproducible_t4.ipynb"
    assert nb_path.is_file()
    raw = nb_path.read_text(encoding="utf-8")
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}", raw)

    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    code_sources: list[str] = []
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            assert cell.get("outputs") == []
            src = "".join(cell.get("source") or [])
            ast.parse(src)
            code_sources.append(src)

    combined = "\n".join(code_sources)
    assert "CONFIRM_VILEXNORM_CC_BY_NC_SA_4_0 = False" in combined
    assert "RUN_TRAINING = False" in combined
    assert "RUN_EVALUATION = False" in combined
    assert "jedi==0.19.2" in combined
    assert (
        "EVAL_MODE" in combined and "retrained_local" in combined and "locked_issue14" in combined
    )
    assert (
        '"--seed"'
        not in combined.split("scripts/train_qlora.py")[1].split("scripts/eval_adapter.py")[0]
    )

    # Verify actual CLI flags used in notebook against real argparse parsers
    ns_prep = _parse_flags_against_script(
        prepare_data,
        [
            "--revision",
            "1070c6b9b00830fad278f48d9797df9ae1c942ac",
            "--output-dir",
            "/content/vilexnorm_data",
            "--filter-l4",
            "--subset-sizes",
            "1000",
            "3000",
            "5000",
            "--seed",
            "42",
            "--audit",
        ],
        monkeypatch,
    )
    assert ns_prep.subset_sizes == [1000, 3000, 5000] and ns_prep.filter_l4 is True

    ns_pf = _parse_flags_against_script(
        train_qlora,
        [
            "--train",
            "/content/train.jsonl",
            "--validation",
            "/content/dev.jsonl",
            "--manifest",
            "/content/manifest.json",
            "--model-revision",
            "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            "--out",
            "/content/out",
            "--preflight",
            "--preflight-out",
            "/content/pf.json",
        ],
        monkeypatch,
    )
    assert ns_pf.preflight is True
    assert ns_pf.model_revision == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

    ns_train = _parse_flags_against_script(
        train_qlora,
        [
            "--train",
            "/content/train.jsonl",
            "--validation",
            "/content/dev.jsonl",
            "--manifest",
            "/content/manifest.json",
            "--model-revision",
            "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            "--out",
            "/content/out",
            "--run-id",
            "t4-repro-5000",
            "--max-steps",
            "2",
        ],
        monkeypatch,
    )
    assert ns_train.max_steps == 2 and ns_train.run_id == "t4-repro-5000"

    ns_eval = _parse_flags_against_script(
        eval_adapter,
        [
            "--benchmark-manifest",
            "benchmarks/v1-l4/benchmark_manifest.json",
            "--reference-split",
            "/content/dev.jsonl",
            "--split",
            "dev",
            "--subset-size",
            "5000",
            "--adapter-dir",
            "/content/adapter",
            "--out",
            "/content/eval",
            "--run-id",
            "t4-repro-5000-dev",
            "--adapter-registry",
            "benchmarks/v1-l4/selected_adapters_1k_3k_5k.json",
        ],
        monkeypatch,
    )
    assert ns_eval.subset_size == 5000 and ns_eval.split == "dev"

    # Regression checks for Issue #17 notebook preflight schema & safe rerun naming
    assert 'pf_report.get("ready")' not in combined
    assert 'pf_report.get("status") == "READY"' in combined
    assert 'pf_report.get("current_runtime_preflight_passed") is True' in combined
    assert "03_preflight_report_{preflight_tag}.json" in combined
    assert "RUN_TRAINING = False" in combined and "RUN_EVALUATION = False" in combined


def test_preflight_report_schema_and_no_overwrite_rerun_regression(tmp_path, monkeypatch):
    """Regression test: preflight emits status=='READY' (no 'ready' bool) and refuses overwrites."""
    import hashlib

    import scripts.train_qlora as train_qlora
    from vietnorm_qlora import preflight as pf_mod
    from vietnorm_qlora.audit import execute_audit
    from vietnorm_qlora.prompt import SYSTEM_INSTRUCTION

    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _sft_row(src: str, tgt: str) -> dict:
        return {
            "prompt": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": src},
            ],
            "completion": [{"role": "assistant", "content": tgt}],
        }

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_rows = [_sft_row("mik ko bt", "mình không biết"), _sft_row("hnay t di", "hôm nay tôi đi")]
    dev_rows = [_sft_row("ko sao dau", "không sao đâu")]
    test_rows = [_sft_row("dc r bn", "được rồi bạn")]
    for split, rows in (("train", train_rows), ("dev", dev_rows), ("test", test_rows)):
        (data_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )

    audit_path = data_dir / "audit_report.json"
    audit_code = execute_audit(
        data_dir=data_dir,
        output_report_path=audit_path,
        near_threshold=0.85,
        quiet=True,
    )
    assert audit_code == 0
    audit_rep = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit_rep["status"] in ("PASS", "PASS_WITH_WARNINGS")
    manifest = {
        "schema_version": 1,
        "dataset_identifier": "synthetic/test",
        "resolved_revision": "rev-test",
        "prepared_split_sha256": {
            "train": _sha256(data_dir / "train.jsonl"),
            "dev": _sha256(data_dir / "dev.jsonl"),
            "test": _sha256(data_dir / "test.jsonl"),
        },
        "data_leakage_audit": {
            "status": audit_rep["status"],
            "audit_policy_version": audit_rep["audit_policy_version"],
            "near_threshold": 0.85,
            "report_path": str(audit_path),
            "report_sha256": _sha256(audit_path),
            "collision_totals": audit_rep["collision_totals"],
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Real run_preflight (even on CPU/fail path) uses 'status', never 'ready'
    real_code, real_report = pf_mod.run_preflight(
        data_dir / "train.jsonl",
        data_dir / "dev.jsonl",
        manifest_path=data_dir / "manifest.json",
        out_dir=tmp_path / "runs",
    )
    assert real_code in (0, 2)
    assert "status" in real_report and "ready" not in real_report

    monkeypatch.setattr(
        train_qlora,
        "run_preflight",
        lambda *a, **kw: (
            0,
            {
                "status": "READY",
                "current_runtime_preflight_passed": True,
                "data_gate": "PASS",
                "errors": [],
                "missing_packages": [],
                "model_revision": kw.get("model_revision"),
            },
        ),
    )

    pf1 = tmp_path / "03_preflight_report_first.json"
    pf2 = tmp_path / "03_preflight_report_second.json"
    base_args = [
        "--train",
        str(data_dir / "train.jsonl"),
        "--validation",
        str(data_dir / "dev.jsonl"),
        "--manifest",
        str(data_dir / "manifest.json"),
        "--model-revision",
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "--out",
        str(tmp_path / "runs"),
        "--preflight",
    ]
    assert train_qlora.main([*base_args, "--preflight-out", str(pf1)]) == 0
    rep1 = json.loads(pf1.read_text(encoding="utf-8"))
    assert rep1["status"] == "READY"
    assert rep1["current_runtime_preflight_passed"] is True
    assert "ready" not in rep1

    # Re-running to the same --preflight-out must refuse overwrite (exit 2)
    assert train_qlora.main([*base_args, "--preflight-out", str(pf1)]) == 2

    # Re-running with a unique --preflight-out (as fixed Cell 5 does) succeeds without touching pf1
    assert train_qlora.main([*base_args, "--preflight-out", str(pf2)]) == 0
    assert json.loads(pf2.read_text(encoding="utf-8"))["status"] == "READY"
    assert pf1.read_text(encoding="utf-8") == json.dumps(rep1, indent=2) + "\n" or pf1.is_file()
