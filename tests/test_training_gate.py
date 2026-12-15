"""Training must refuse data without a matching PASS audit (Issue #26). CPU-only, synthetic."""

import json
import sys
import types
from pathlib import Path

import pytest

from scripts import audit_data, prepare_data, train_qlora
from tests.test_prepare_data import FakeDataset, install_fake_datasets
from vietnorm_qlora import cli, training_gate

HEAVY = ("torch", "datasets", "transformers", "peft", "trl", "bitsandbytes", "accelerate")
ROWS = [
    {"original": "bí mật huấn luyện", "normalized": "đích huấn luyện", "type": "train"},
    {"original": "con mèo trắng ngủ", "normalized": "mèo ngủ rồi", "type": "train"},
    {"original": "xe đạp hỏng phanh", "normalized": "đi sửa xe", "type": "dev"},
    {"original": "0123456789", "normalized": "chuỗi số", "type": "test"},
]


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Splits and manifest from the real prepare script, audited before the subset."""
    install_fake_datasets(monkeypatch, FakeDataset(ROWS))
    assert (
        prepare_data.main(
            ["--source", "hf", "--audit", "--max-train", "1", "--output-dir", str(tmp_path)]
        )
        == 0
    )
    return tmp_path


class HeavyImportFinder:
    """Record every attempt to import a training library, then fail it."""

    def __init__(self):
        self.attempts = []

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in HEAVY:
            self.attempts.append(name)
            raise ImportError(f"blocked: {name}")
        return None


class RecordingModule(types.ModuleType):
    """Already-imported training library: record every attribute that is used."""

    def __init__(self, name, used):
        super().__init__(name)
        self._used = used

    def __getattr__(self, attribute):
        self._used.append(f"{self.__name__}.{attribute}")
        raise AttributeError(attribute)


def run_without_heavy_modules(args):
    """Return (main result or ImportError, attempted imports)."""
    finder = HeavyImportFinder()
    with pytest.MonkeyPatch.context() as patch:
        for name in HEAVY:
            patch.delitem(sys.modules, name, raising=False)
        patch.setattr(sys, "meta_path", [finder, *sys.meta_path])
        try:
            result = train_qlora.main(args)
        except ImportError as error:
            result = error
    return result, finder.attempts


def run_with_loaded_heavy_modules(args):
    used = []
    with pytest.MonkeyPatch.context() as patch:
        for name in HEAVY:
            patch.setitem(sys.modules, name, RecordingModule(name, used))
        result = train_qlora.main(args)
    return result, used


def train_args(data_dir, *extra):
    return [
        "--train",
        str(data_dir / "train.jsonl"),
        "--validation",
        str(data_dir / "dev.jsonl"),
        "--out",
        str(data_dir / "runs"),
        *extra,
    ]


def assert_allowed(args):
    result, attempts = run_without_heavy_modules(args)
    assert isinstance(result, ImportError)
    assert attempts == ["torch"]


def assert_refused(args, capsys, reason):
    capsys.readouterr()
    assert run_without_heavy_modules(args) == (2, [])
    err = capsys.readouterr().err
    assert reason in err
    assert "audit_data.py" in err
    for row in ROWS:
        assert row["original"] not in err and row["normalized"] not in err
    assert run_with_loaded_heavy_modules(args) == (2, [])


def edit_manifest(data_dir, change):
    path = data_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_matching_pass_audit_from_prepare_is_allowed(data_dir):
    assert_allowed(train_args(data_dir))


@pytest.mark.parametrize("command", ["script", "cli"])
def test_matching_pass_audit_from_files_is_allowed(data_dir, command):
    edit_manifest(data_dir, lambda m: m.pop("data_leakage_audit"))
    args = ["--data-dir", str(data_dir), "--update-manifest", "--quiet"]
    if command == "script":
        assert audit_data.main(args) == 0
    else:
        assert not cli.main(["audit", *args])
    assert_allowed(train_args(data_dir))


def test_missing_manifest_is_refused(data_dir, capsys):
    (data_dir / "manifest.json").unlink()
    assert_refused(train_args(data_dir), capsys, "not found")


def test_explicit_manifest_path(data_dir, capsys):
    other = data_dir / "other.json"
    (data_dir / "manifest.json").rename(other)
    assert_refused(train_args(data_dir), capsys, "not found")
    assert_allowed(train_args(data_dir, "--manifest", str(other)))


@pytest.mark.parametrize(
    "content", [b"{bi mat", b"\xff\xfe", b"", b"[" * 100_000], ids=["json", "utf8", "empty", "deep"]
)
def test_unreadable_manifest_is_refused(data_dir, capsys, content):
    (data_dir / "manifest.json").write_bytes(content)
    assert_refused(train_args(data_dir), capsys, "not valid UTF-8 JSON")


@pytest.mark.parametrize("content", ["[]", "null", "{}", '{"data_leakage_audit": []}'])
def test_manifest_without_audit_object_is_refused(data_dir, capsys, content):
    (data_dir / "manifest.json").write_text(content, encoding="utf-8")
    assert_refused(train_args(data_dir), capsys, "data_leakage_audit")


@pytest.mark.parametrize("field", ["status", "has_leakage", "audit_scope", "split_sha256"])
def test_missing_audit_field_is_refused(data_dir, capsys, field):
    edit_manifest(data_dir, lambda m: m["data_leakage_audit"].pop(field))
    assert_refused(train_args(data_dir), capsys, field)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "FAIL"),
        ("status", "pass"),
        ("status", None),
        ("status", ["PASS"]),
        ("has_leakage", True),
        ("has_leakage", 0),
        ("has_leakage", None),
        ("has_leakage", "false"),
        ("audit_scope", "after_subset"),
        ("audit_scope", None),
        ("split_sha256", []),
        ("split_sha256", {}),
        ("split_sha256", {"train": None, "dev": None, "test": None}),
    ],
)
def test_invalid_audit_field_is_refused(data_dir, capsys, field, value):
    edit_manifest(data_dir, lambda m: m["data_leakage_audit"].update({field: value}))
    assert_refused(train_args(data_dir), capsys, field)


@pytest.mark.parametrize("name", ["train", "dev"])
def test_changed_split_with_same_row_count_is_refused(data_dir, capsys, name):
    path = data_dir / f"{name}.jsonl"
    content = path.read_bytes()
    path.write_bytes(content.replace(b"assistant", b"assistanx"))
    assert len(path.read_bytes()) == len(content) and path.read_bytes() != content
    assert_refused(train_args(data_dir), capsys, "split_sha256")


@pytest.mark.parametrize("name", ["train", "dev"])
def test_missing_split_file_is_refused(data_dir, capsys, name):
    (data_dir / f"{name}.jsonl").unlink()
    assert_refused(train_args(data_dir), capsys, "not found")


@pytest.mark.parametrize(
    ("train", "validation"), [("test", "dev"), ("train", "test"), ("dev", "train")]
)
def test_splits_in_the_wrong_role_are_refused(data_dir, capsys, train, validation):
    args = [
        "--train",
        str(data_dir / f"{train}.jsonl"),
        "--validation",
        str(data_dir / f"{validation}.jsonl"),
    ]
    assert_refused(args, capsys, "split_sha256")


def test_data_written_with_allow_leakage_is_refused(tmp_path, monkeypatch, capsys):
    rows = [*ROWS, {**ROWS[0], "type": "test"}]
    install_fake_datasets(monkeypatch, FakeDataset(rows))
    args = ["--source", "hf", "--audit", "--allow-leakage", "--output-dir", str(tmp_path)]
    assert prepare_data.main(args) == 0
    assert_refused(train_args(tmp_path), capsys, "status")
    # audit_data.py --allow-leakage only changes its own exit code.
    args = ["--data-dir", str(tmp_path), "--update-manifest", "--allow-leakage", "--quiet"]
    assert audit_data.main(args) == 0
    assert_refused(train_args(tmp_path), capsys, "status")


def test_prepare_without_audit_is_refused(data_dir, capsys):
    assert prepare_data.main(["--source", "hf", "--output-dir", str(data_dir)]) == 0
    assert_refused(train_args(data_dir), capsys, "data_leakage_audit")


def test_audit_without_update_manifest_does_not_open_the_gate(data_dir, capsys):
    path = data_dir / "train.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    assert audit_data.main(["--data-dir", str(data_dir), "--quiet"]) == 0
    assert_refused(train_args(data_dir), capsys, "split_sha256")
    assert audit_data.main(["--data-dir", str(data_dir), "--update-manifest", "--quiet"]) == 0
    assert_allowed(train_args(data_dir))


def test_there_is_no_bypass_flag(data_dir):
    with pytest.raises(SystemExit) as error:
        train_qlora.main(train_args(data_dir, "--allow-leakage"))
    assert error.value.code == 2


@pytest.mark.parametrize("name", ["t[1].jsonl", "t*.jsonl", "t?.jsonl", "{t1,t2}.jsonl", "ab::t1"])
@pytest.mark.parametrize("option", ["--train", "--validation"])
def test_path_the_loader_could_expand_is_refused(data_dir, capsys, option, name):
    args = train_args(data_dir)
    args[args.index(option) + 1] = str(data_dir / name)
    assert_refused(args, capsys, "pattern")


def test_audited_file_with_glob_name_cannot_stand_in_for_another_file(data_dir, capsys):
    (data_dir / "t[1].jsonl").write_bytes((data_dir / "train.jsonl").read_bytes())
    (data_dir / "t1.jsonl").write_text("unaudited", encoding="utf-8")
    args = train_args(data_dir)
    args[1] = str(data_dir / "t[1].jsonl")
    assert_refused(args, capsys, "pattern")


def test_glob_in_working_directory_is_refused(data_dir, capsys, monkeypatch):
    work = data_dir / "run[1]"
    work.mkdir()
    for name in ("train.jsonl", "dev.jsonl", "manifest.json"):
        (work / name).write_bytes((data_dir / name).read_bytes())
    monkeypatch.chdir(work)
    assert_refused(["--train", "train.jsonl", "--validation", "dev.jsonl"], capsys, "pattern")


def test_loader_receives_the_absolute_paths_that_were_checked(data_dir, monkeypatch):
    class Loaded(Exception):
        pass

    calls = []

    def load_dataset(kind, data_files):
        calls.append((kind, data_files))
        raise Loaded

    for name in HEAVY:
        module = types.ModuleType(name)
        module.load_dataset = load_dataset
        module.cuda = types.SimpleNamespace(is_available=lambda: True)
        for attribute in (
            "AutoModelForCausalLM",
            "AutoTokenizer",
            "BitsAndBytesConfig",
            "LoraConfig",
            "SFTConfig",
            "SFTTrainer",
        ):
            setattr(module, attribute, None)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.chdir(data_dir)
    with pytest.raises(Loaded):
        train_qlora.main(["--train", "train.jsonl", "--validation", "dev.jsonl"])
    cwd = Path.cwd()
    assert calls == [
        ("json", {"train": str(cwd / "train.jsonl"), "validation": str(cwd / "dev.jsonl")})
    ]


@pytest.mark.parametrize("target", ["manifest.json", "train.jsonl", "dev.jsonl"])
@pytest.mark.parametrize("method", ["open", "is_file"])
def test_unreadable_file_is_refused(data_dir, capsys, monkeypatch, target, method):
    original = getattr(Path, method)

    def denied(self, *args, **kwargs):
        if self.name == target:
            raise PermissionError(13, "Permission denied", str(self))
        return original(self, *args, **kwargs)

    if method == "open":
        # Path.read_text does not call Path.open on every supported Python version.
        read_text = Path.read_text
        monkeypatch.setattr(
            Path,
            "read_text",
            lambda self, *a, **k: denied(self) if self.name == target else read_text(self, *a, **k),
        )
    monkeypatch.setattr(Path, method, denied)
    assert_refused(train_args(data_dir), capsys, "cannot read")


def test_parser_error_is_not_chained_to_the_refusal(data_dir):
    (data_dir / "manifest.json").write_text("{bí mật", encoding="utf-8")
    with pytest.raises(training_gate.TrainingDataError) as error:
        training_gate.check_training_data(data_dir / "train.jsonl", data_dir / "dev.jsonl")
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__


def write_rows(path, *rows):
    path.write_text(
        "".join(
            json.dumps(prepare_data.format_example(row), ensure_ascii=False) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


UNRELATED = {"original": "câu không liên quan gì", "normalized": "hoàn toàn khác"}
HELD_OUT = ("dev", "test")


@pytest.mark.parametrize("how", ["flag", "file on disk"])
@pytest.mark.parametrize("command", ["script", "cli"])
@pytest.mark.parametrize("split", HELD_OUT)
def test_replaced_held_out_split_cannot_turn_fail_into_pass(data_dir, capsys, split, command, how):
    leaked = next(row for row in ROWS if row["type"] == split)
    write_rows(data_dir / "train.jsonl", ROWS[0], leaked)
    args = ["--data-dir", str(data_dir), "--update-manifest", "--quiet"]
    assert audit_data.main(args) == 1
    assert_refused(train_args(data_dir), capsys, "status")
    before = (data_dir / "manifest.json").read_bytes()

    if how == "flag":
        other = data_dir / "other.jsonl"
        args += [f"--{split}", str(other)]
    else:
        other = data_dir / f"{split}.jsonl"
    write_rows(other, UNRELATED)
    report = (data_dir / "audit_report.json").read_bytes()
    if command == "script":
        assert audit_data.main(args) == 2
    else:
        with pytest.raises(SystemExit) as caught:
            cli.main(["audit", *args])
        assert caught.value.code == 2
    err = capsys.readouterr().err
    assert f"prepared_split_sha256['{split}']" in err and "prepare_data.py" in err
    assert UNRELATED["original"] not in err
    # A refused audit must leave the recorded FAIL and the report untouched.
    assert (data_dir / "manifest.json").read_bytes() == before
    assert (data_dir / "audit_report.json").read_bytes() == report
    assert_refused(train_args(data_dir), capsys, "status")


@pytest.mark.parametrize("split", HELD_OUT)
def test_held_out_split_may_move_but_not_change(data_dir, split):
    moved = data_dir / "moved.jsonl"
    (data_dir / f"{split}.jsonl").rename(moved)
    args = ["--data-dir", str(data_dir), "--update-manifest", "--quiet", f"--{split}", str(moved)]
    assert audit_data.main(args) == 0
    extra = ["--validation", str(moved)] if split == "dev" else []
    assert_allowed(train_args(data_dir, *extra))


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "x", {"dev": None, "test": None}, {"dev": "", "test": ""}],
    ids=["null", "list", "empty", "str", "null hashes", "blank hashes"],
)
def test_manifest_without_prepared_hashes_is_refused(data_dir, capsys, value):
    edit_manifest(data_dir, lambda m: m.update(prepared_split_sha256=value))
    assert_refused(train_args(data_dir), capsys, "prepare_data.py")
    before = (data_dir / "manifest.json").read_bytes()
    args = ["--data-dir", str(data_dir), "--update-manifest", "--quiet"]
    assert audit_data.main(args) == 2
    assert "prepare_data.py" in capsys.readouterr().err
    assert (data_dir / "manifest.json").read_bytes() == before


def test_manifest_from_before_prepared_hashes_is_refused(data_dir, capsys):
    edit_manifest(data_dir, lambda m: m.pop("prepared_split_sha256"))
    assert_refused(train_args(data_dir), capsys, "prepare_data.py")


@pytest.mark.parametrize("field", ["prepared", "audited"])
@pytest.mark.parametrize("value", ["0" * 64, None, 5, "delete"])
@pytest.mark.parametrize("split", HELD_OUT)
def test_audited_held_out_hash_must_equal_the_prepared_hash(data_dir, capsys, split, value, field):
    def change(manifest):
        if field == "prepared":
            hashes = manifest["prepared_split_sha256"]
        else:
            hashes = manifest["data_leakage_audit"]["split_sha256"]
        if value == "delete":
            del hashes[split]
        else:
            hashes[split] = value

    edit_manifest(data_dir, change)
    assert_refused(train_args(data_dir), capsys, f"prepared_split_sha256['{split}']")


def test_equal_but_invalid_hashes_are_refused(data_dir, capsys):
    def change(manifest):
        manifest["prepared_split_sha256"]["test"] = None
        manifest["data_leakage_audit"]["split_sha256"]["test"] = None

    edit_manifest(data_dir, change)
    assert_refused(train_args(data_dir), capsys, "prepared_split_sha256['test']")


def test_gate_does_not_need_the_test_file(data_dir):
    (data_dir / "test.jsonl").unlink()
    assert_allowed(train_args(data_dir))


def test_gate_never_opens_the_test_file(data_dir, monkeypatch):
    opened = []
    original = training_gate.sha256_file
    monkeypatch.setattr(
        training_gate, "sha256_file", lambda path: opened.append(path.name) or original(path)
    )
    assert_allowed(train_args(data_dir))
    assert opened == ["train.jsonl", "dev.jsonl"]


@pytest.mark.parametrize("command", ["prepare", "audit"])
def test_loose_threshold_does_not_open_the_gate(tmp_path, monkeypatch, capsys, command):
    near = {"original": "0123456788", "normalized": "khác", "type": "train"}
    install_fake_datasets(monkeypatch, FakeDataset([*ROWS, near]))
    args = ["--audit", "--source", "hf", "--output-dir", str(tmp_path)]
    assert prepare_data.main(args) == 1
    if command == "prepare":
        assert prepare_data.main([*args, "--near-threshold", "1.0"]) == 0
    else:
        assert prepare_data.main(args[1:]) == 0
        args = ["--data-dir", str(tmp_path), "--update-manifest", "--quiet"]
        assert audit_data.main([*args, "--near-threshold", "1.0"]) == 0
    assert_refused(train_args(tmp_path), capsys, "threshold")


@pytest.mark.parametrize("threshold", ["0.85", "0.7", "0.01"])
def test_default_and_stricter_thresholds_are_allowed(data_dir, threshold):
    rows = ["--data-dir", str(data_dir), "--update-manifest", "--quiet"]
    # Stricter audits may find collisions; only the recorded config is under test here.
    assert audit_data.main(rows) == 0
    edit_manifest(
        data_dir,
        lambda m: m["data_leakage_audit"]["near_duplicate_config"].update(
            threshold=float(threshold)
        ),
    )
    assert_allowed(train_args(data_dir))


@pytest.mark.parametrize(
    "threshold",
    [
        0.8500001,
        0.9,
        1.0,
        1,
        0,
        0.0,
        -0.5,
        True,
        False,
        None,
        "0.85",
        [0.85],
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_threshold_is_refused(data_dir, capsys, threshold):
    edit_manifest(
        data_dir,
        lambda m: m["data_leakage_audit"]["near_duplicate_config"].update(threshold=threshold),
    )
    assert_refused(train_args(data_dir), capsys, "threshold")


@pytest.mark.parametrize("config", [None, [], "x", {}, "delete"])
def test_missing_near_duplicate_config_is_refused(data_dir, capsys, config):
    def change(manifest):
        audit = manifest["data_leakage_audit"]
        if config == "delete":
            del audit["near_duplicate_config"]
        else:
            audit["near_duplicate_config"] = config

    edit_manifest(data_dir, change)
    assert_refused(train_args(data_dir), capsys, "near_duplicate_config")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("method", "none"),
        ("unicode_normalization", "NFKC"),
        ("case_fold", False),
        ("case_fold", 1),
        ("collapse_whitespace", False),
        ("collapse_whitespace", 1.0),
        ("extra", True),
        ("method", "delete"),
    ],
)
def test_changed_near_duplicate_config_is_refused(data_dir, capsys, field, value):
    def change(manifest):
        config = manifest["data_leakage_audit"]["near_duplicate_config"]
        if value == "delete":
            del config[field]
        else:
            config[field] = value

    edit_manifest(data_dir, change)
    assert_refused(train_args(data_dir), capsys, "near_duplicate_config")


def test_train_subset_with_its_own_manifest_is_allowed(data_dir, capsys):
    subset = data_dir / "subset"
    subset.mkdir()
    write_rows(subset / "train.jsonl", ROWS[0], ROWS[1])
    args = train_args(data_dir)
    args[1] = str(subset / "train.jsonl")
    assert_refused([*args, "--manifest", str(data_dir / "manifest.json")], capsys, "split_sha256")
    manifest = subset / "manifest.json"
    manifest.write_bytes((data_dir / "manifest.json").read_bytes())
    assert (
        audit_data.main(
            [
                "--data-dir",
                str(data_dir),
                "--train",
                str(subset / "train.jsonl"),
                "--manifest",
                str(manifest),
                "--update-manifest",
                "--quiet",
            ]
        )
        == 0
    )
    assert_allowed(args)


def test_audit_without_update_manifest_does_not_need_prepared_hashes(data_dir):
    (data_dir / "manifest.json").unlink()
    assert audit_data.main(["--data-dir", str(data_dir), "--quiet"]) == 0


def test_pass_with_warnings_is_allowed_for_dev_test_near_dup_only(tmp_path, monkeypatch, capsys):
    rows = [
        {"original": "câu huấn luyện riêng biệt", "normalized": "đích train", "type": "train"},
        {"original": "một câu khá dài trong dev 01", "normalized": "đích dev", "type": "dev"},
        {"original": "một câu khá dài trong dev 02", "normalized": "đích test", "type": "test"},
    ]
    install_fake_datasets(monkeypatch, FakeDataset(rows))
    assert prepare_data.main(["--source", "hf", "--audit", "--output-dir", str(tmp_path)]) == 0
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_leakage_audit"]["status"] == "PASS_WITH_WARNINGS"
    assert manifest["data_leakage_audit"]["audit_policy_version"] == "l4-v1"
    assert_allowed(train_args(tmp_path))

    # Tampered policy version or missing warnings or non-zero train collision must be refused
    edit_manifest(tmp_path, lambda m: m["data_leakage_audit"].update(audit_policy_version="l4-v0"))
    assert_refused(train_args(tmp_path), capsys, "audit_policy_version")

    edit_manifest(
        tmp_path,
        lambda m: m["data_leakage_audit"].update(audit_policy_version="l4-v1", warnings=[]),
    )
    assert_refused(train_args(tmp_path), capsys, "warnings")

    edit_manifest(
        tmp_path,
        lambda m: (
            m["data_leakage_audit"].update(warnings=["w"]),
            m["data_leakage_audit"]["cross_split_collisions"]["train-test"].update(
                near_duplicate_original=1
            ),
        ),
    )
    assert_refused(train_args(tmp_path), capsys, "train-test")


def test_forged_pass_with_nonzero_collisions_is_refused(data_dir, capsys):
    edit_manifest(
        data_dir,
        lambda m: m["data_leakage_audit"]["internal_collisions"]["train"].update(
            exact_pair_duplicates=1
        ),
    )
    assert_refused(train_args(data_dir), capsys, "exact_pair_duplicates")


def test_inconsistent_split_sizes_or_collision_totals_are_refused(data_dir, capsys):
    edit_manifest(
        data_dir,
        lambda m: m["data_leakage_audit"]["split_sizes"].update(train=999),
    )
    assert_refused(train_args(data_dir), capsys, "split_sizes")

    edit_manifest(
        data_dir,
        lambda m: (
            m["data_leakage_audit"]["split_sizes"].update(train=2),
            m["data_leakage_audit"]["collision_totals"].update(cross_split_exact_original=1),
        ),
    )
    assert_refused(train_args(data_dir), capsys, "collision_totals")
