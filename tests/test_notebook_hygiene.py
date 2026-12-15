"""Hygiene and consistency checks for reproducible notebook, CITATION.cff, and release docs."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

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
    for rel in ("MODEL_CARD.md", "DATA.md", "docs/results_summary.md", "docs/release_checklist.md"):
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing documentation file: {rel}"
    data_md = (REPO_ROOT / "DATA.md").read_text(encoding="utf-8")
    assert "CC BY-NC-SA 4.0" in data_md
    assert "Apache License 2.0" in data_md


def test_reproducible_notebook_is_valid_raw_free_and_opt_in():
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
    assert "scripts/prepare_data.py" in combined
    assert "scripts/train_qlora.py" in combined
    assert "scripts/eval_adapter.py" in combined
