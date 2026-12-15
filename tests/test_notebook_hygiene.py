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
