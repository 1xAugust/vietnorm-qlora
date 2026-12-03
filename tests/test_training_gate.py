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
    assert prepare_data.main(["--audit", "--max-train", "1", "--output-dir", str(tmp_path)]) == 0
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
        "--train", str(data_dir / "train.jsonl"),
        "--validation", str(data_dir / "dev.jsonl"),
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
        "--train", str(data_dir / f"{train}.jsonl"),
        "--validation", str(data_dir / f"{validation}.jsonl"),
    ]
    assert_refused(args, capsys, "split_sha256")


def test_data_written_with_allow_leakage_is_refused(tmp_path, monkeypatch, capsys):
    rows = [*ROWS, {**ROWS[0], "type": "test"}]
    install_fake_datasets(monkeypatch, FakeDataset(rows))
    args = ["--audit", "--allow-leakage", "--output-dir", str(tmp_path)]
    assert prepare_data.main(args) == 0
    assert_refused(train_args(tmp_path), capsys, "status")
    # audit_data.py --allow-leakage only changes its own exit code.
    args = ["--data-dir", str(tmp_path), "--update-manifest", "--allow-leakage", "--quiet"]
    assert audit_data.main(args) == 0
    assert_refused(train_args(tmp_path), capsys, "status")


def test_prepare_without_audit_is_refused(data_dir, capsys):
    assert prepare_data.main(["--output-dir", str(data_dir)]) == 0
    assert_refused(train_args(data_dir), capsys, "data_leakage_audit")


def test_audit_without_update_manifest_does_not_open_the_gate(data_dir, capsys):
    path = data_dir / "train.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    assert audit_data.main(["--data-dir", str(data_dir), "--quiet"]) == 0
    assert_refused(train_args(data_dir), capsys, "split_sha256")
    assert (
        audit_data.main(["--data-dir", str(data_dir), "--update-manifest", "--quiet"]) == 0
    )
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
            "AutoModelForCausalLM", "AutoTokenizer", "BitsAndBytesConfig",
            "LoraConfig", "SFTConfig", "SFTTrainer",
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
            Path, "read_text", lambda self, *a, **k: denied(self) if self.name == target
            else read_text(self, *a, **k),
        )
    monkeypatch.setattr(Path, method, denied)
    assert_refused(train_args(data_dir), capsys, "cannot read")


def test_parser_error_is_not_chained_to_the_refusal(data_dir):
    (data_dir / "manifest.json").write_text("{bí mật", encoding="utf-8")
    with pytest.raises(training_gate.TrainingDataError) as error:
        training_gate.check_training_data(data_dir / "train.jsonl", data_dir / "dev.jsonl")
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__
