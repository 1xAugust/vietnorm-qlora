import hashlib
import json
import types

import pytest

from scripts import prepare_data


class FakeDataset:
    def __init__(
        self,
        rows,
        *,
        column_names=("original", "normalized", "type"),
        fingerprint="fake-fingerprint",
        resolved_revision="resolved-commit",
    ):
        self._rows = list(rows)
        self.column_names = list(column_names)
        self._fingerprint = fingerprint
        self.info = types.SimpleNamespace(dataset_revision=resolved_revision)

    def __iter__(self):
        return iter(self._rows)

    def __len__(self):
        return len(self._rows)

    def filter(self, predicate):
        return FakeDataset(
            [row for row in self._rows if predicate(row)],
            column_names=self.column_names,
            fingerprint=self._fingerprint,
            resolved_revision=self.info.dataset_revision,
        )

    def unique(self, column):
        return list(dict.fromkeys(row[column] for row in self._rows))


def install_fake_datasets(monkeypatch, dataset):
    calls = []
    module = types.ModuleType("datasets")

    def load_dataset(identifier, **kwargs):
        calls.append((identifier, kwargs))
        return dataset

    module.load_dataset = load_dataset
    monkeypatch.setitem(__import__("sys").modules, "datasets", module)
    return calls


def test_manifest_is_stable_and_records_provenance_without_row_text(tmp_path, monkeypatch):
    rows = [
        {"original": "train input one", "normalized": "train output one", "type": "train"},
        {"original": "train input two", "normalized": "train output two", "type": "train"},
        {
            "original": "train input three",
            "normalized": "train output three",
            "type": "train",
        },
        {"original": "dev input", "normalized": "dev output", "type": "dev"},
        {"original": "test input", "normalized": "test output", "type": "test"},
    ]
    dataset = FakeDataset(rows)
    calls = install_fake_datasets(monkeypatch, dataset)
    first_output = tmp_path / "first"
    second_output = tmp_path / "second"

    common_args = [
        "--source",
        "hf",
        "--dataset",
        "synthetic/ViLexNorm",
        "--revision",
        "requested-commit",
        "--max-train",
        "2",
        "--seed",
        "7",
    ]
    prepare_data.main([*common_args, "--output-dir", str(first_output)])
    prepare_data.main([*common_args, "--output-dir", str(second_output)])

    assert calls == [
        ("synthetic/ViLexNorm", {"split": "train", "revision": "requested-commit"}),
        ("synthetic/ViLexNorm", {"split": "train", "revision": "requested-commit"}),
    ]
    first_manifest_bytes = (first_output / "manifest.json").read_bytes()
    assert first_manifest_bytes == (second_output / "manifest.json").read_bytes()
    manifest = json.loads(first_manifest_bytes)
    assert manifest == {
        "dataset_identifier": "synthetic/ViLexNorm",
        "fingerprint": "fake-fingerprint",
        "input_schema": ["original", "normalized", "type"],
        "max_train": 2,
        "prepared_split_sha256": {
            name: hashlib.sha256((first_output / f"{name}.jsonl").read_bytes()).hexdigest()
            for name in ("dev", "test")
        },
        "requested_revision": "requested-commit",
        "resolved_revision": "resolved-commit",
        "seed": 7,
        "split_counts": {
            "dev": {"after_subset": 1, "before_subset": 1},
            "test": {"after_subset": 1, "before_subset": 1},
            "train": {"after_subset": 2, "before_subset": 3},
        },
        "unique_type_values": ["dev", "test", "train"],
    }
    manifest_text = first_manifest_bytes.decode("utf-8")
    assert all(row["original"] not in manifest_text for row in rows)
    assert all(row["normalized"] not in manifest_text for row in rows)

    train_rows = [
        json.loads(line)
        for line in (first_output / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(train_rows) == 2
    assert all(set(row) == {"prompt", "completion"} for row in train_rows)
    assert all(row["prompt"][0]["content"] == prepare_data.INSTRUCTION for row in train_rows)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            [
                {"original": "train input", "normalized": "train output", "type": "train"},
                {"original": "dev input", "normalized": "dev output", "type": "dev"},
            ],
            "missing expected values: test",
        ),
        (
            [
                {"original": "train input", "normalized": "train output", "type": "train"},
                {"original": "dev input", "normalized": "dev output", "type": "dev"},
                {"original": "test input", "normalized": "test output", "type": "test"},
                {
                    "original": "unexpected input",
                    "normalized": "unexpected output",
                    "type": "validation",
                },
            ],
            "unexpected values: 'validation'",
        ),
    ],
)
def test_rejects_type_values_that_are_not_exactly_the_permitted_splits(
    tmp_path, monkeypatch, rows, message
):
    install_fake_datasets(monkeypatch, FakeDataset(rows))

    with pytest.raises(ValueError, match=message):
        prepare_data.main(["--source", "hf", "--output-dir", str(tmp_path)])


def test_rejects_missing_required_columns(tmp_path, monkeypatch):
    dataset = FakeDataset([], column_names=("original", "type"))
    install_fake_datasets(monkeypatch, dataset)

    with pytest.raises(ValueError, match="missing required columns: normalized"):
        prepare_data.main(["--source", "hf", "--output-dir", str(tmp_path)])


def test_hf_dataset_without_type_column_gives_helpful_error(tmp_path, monkeypatch):
    dataset = FakeDataset([], column_names=("original", "normalized", "input", "output"))
    install_fake_datasets(monkeypatch, dataset)
    with pytest.raises(ValueError, match=r"missing required columns: type.*ngxtnhi/ViLexNorm"):
        prepare_data.main(
            ["--source", "hf", "--dataset", "visolex/ViLexNorm", "--output-dir", str(tmp_path)]
        )


def _write_csv_dir(csv_dir, splits):
    csv_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        lines = [",original,normalized\n"]
        for idx, (orig, norm) in enumerate(rows):
            lines.append(f'{idx},"{orig}","{norm}"\n')
        (csv_dir / f"{name}.csv").write_text("".join(lines), encoding="utf-8")


def test_official_local_csv_l4_filtering_and_nested_subsets(tmp_path):
    from vietnorm_qlora import training_gate

    csv_dir = tmp_path / "official_csv"
    splits = {
        "train": [
            ("cau mot khac biet", "Câu một khác biệt"),
            ("cau mot khac biet", "Câu một khác biệt"),  # internal exact pair duplicate
            ("cau gan giong dev 1234567890", "Target khac hoan toan"),  # near-dup vs dev
            ("cau gan giong test abcdefghij", "Target khac hoan toan"),  # near-dup vs test
            ("cau hai rieng biet", "Câu hai riêng biệt"),
            ("cau ba doc lap", "Câu ba độc lập"),
            ("cau bon binh thuong", "Câu bốn bình thường"),
            ("cau nam hoan chinh", "Câu năm hoàn chỉnh"),
            ("cau sau khong trung", "Câu sáu không trùng"),
        ],
        "dev": [
            ("cau gan giong dev 123456789x", "Đích dev hoàn toàn khác"),
            ("cau dev thu hai dai hon nhieu", "Đích dev thứ hai"),
        ],
        "test": [
            ("cau gan giong test abcdefghix", "Đích test hoàn toàn khác"),
            ("cau dev thu hai dai hon nhieu a", "Đích test near-dup với dev"),  # dev-test near-dup
        ],
    }
    _write_csv_dir(csv_dir, splits)

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    args = [
        "--dataset",
        "synthetic/local-vilexnorm",
        "--csv-dir",
        str(csv_dir),
        "--filter-l4",
        "--subset-sizes",
        "2",
        "4",
        "6",
        "--seed",
        "42",
        "--audit",
    ]
    assert prepare_data.main([*args, "--output-dir", str(out_a)]) == 0
    assert prepare_data.main([*args, "--output-dir", str(out_b)]) == 0

    # Reproducibility: identical manifest, subsets_index & subset bytes across runs
    assert (out_a / "manifest.json").read_bytes() == (out_b / "manifest.json").read_bytes()
    assert (out_a / "subsets_index.json").read_bytes() == (
        out_b / "subsets_index.json"
    ).read_bytes()
    for k in ("2", "4", "6"):
        for fname in (
            "train.jsonl",
            "dev.jsonl",
            "test.jsonl",
            "manifest.json",
            "audit_report.json",
        ):
            assert (out_a / "subsets" / k / fname).read_bytes() == (
                out_b / "subsets" / k / fname
            ).read_bytes()

    # Check LF line endings (no CRLF)
    for jsonl in out_a.rglob("*.jsonl"):
        assert b"\r\n" not in jsonl.read_bytes()

    parent_manifest = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    parent_sha = hashlib.sha256((out_a / "manifest.json").read_bytes()).hexdigest()
    subsets_index = json.loads((out_a / "subsets_index.json").read_text(encoding="utf-8"))
    assert subsets_index["parent_manifest_sha256"] == parent_sha
    assert parent_manifest["resolved_revision"] is None
    assert parent_manifest["source_provenance"] == {
        "mode": "local-csv-custom",
        "verified_official_csv_sha256": False,
    }
    assert parent_manifest["train_filtering"] == {
        "dev_rows_unchanged": 2,
        "near_duplicate_threshold": 0.85,
        "policy_version": "l4-v1",
        "removed_cross_split_rows": 2,
        "removed_internal_exact_pair_rows": 1,
        "test_rows_unchanged": 2,
        "total_removed_train_rows": 3,
        "train_rows_after_filter": 6,
        "train_rows_before_filter": 9,
    }
    assert parent_manifest["data_leakage_audit"]["status"] == "PASS_WITH_WARNINGS"
    assert parent_manifest["data_leakage_audit"]["audit_policy_version"] == "l4-v1"

    # Nested property: 2 subset is prefix of 4 subset, 4 subset is prefix of 6 subset
    lines_2 = (out_a / "subsets" / "2" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    lines_4 = (out_a / "subsets" / "4" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    lines_6 = (out_a / "subsets" / "6" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines_2) == 2 and len(lines_4) == 4 and len(lines_6) == 6
    assert lines_4[:2] == lines_2
    assert lines_6[:4] == lines_4

    # Parent dev/test untouched & identical across subsets; parent_manifest_sha256 matches immutable manifest.json
    parent_report = json.loads((out_a / "audit_report.json").read_text(encoding="utf-8"))
    assert parent_report["split_sizes"]["train"] == 6
    for k in (2, 4, 6):
        sub_dir = out_a / "subsets" / str(k)
        assert (sub_dir / "dev.jsonl").read_bytes() == (out_a / "dev.jsonl").read_bytes()
        assert (sub_dir / "test.jsonl").read_bytes() == (out_a / "test.jsonl").read_bytes()
        sub_manifest_bytes = (sub_dir / "manifest.json").read_bytes()
        sub_manifest = json.loads(sub_manifest_bytes)
        assert sub_manifest["parent_manifest"]["manifest_sha256"] == parent_sha
        assert (
            subsets_index["subsets"][str(k)]["manifest_sha256"]
            == hashlib.sha256(sub_manifest_bytes).hexdigest()
        )
        sub_report = json.loads((sub_dir / "audit_report.json").read_text(encoding="utf-8"))
        assert sub_report["split_sizes"]["train"] == k
        training_gate.check_training_data(sub_dir / "train.jsonl", sub_dir / "dev.jsonl")


def test_filter_l4_does_not_use_target_normalized_text(tmp_path):
    from vietnorm_qlora.audit import filter_train_split_l4

    # Train row has DIFFERENT original from dev/test, but IDENTICAL normalized target -> MUST NOT be removed
    train_rows = [{"original": "input hoan toan khac", "normalized": "Đích giống hệt nhau"}]
    dev_rows = [{"original": "cau dev khac han", "normalized": "Đích giống hệt nhau"}]
    test_rows = [{"original": "cau test khac han", "normalized": "Đích giống hệt nhau"}]
    kept, summary = filter_train_split_l4(train_rows, dev_rows, test_rows)
    assert len(kept) == 1
    assert summary["removed_cross_split_rows"] == 0


def test_subset_sizes_validation_rejects_invalid_and_oversized(tmp_path):
    csv_dir = tmp_path / "csv"
    _write_csv_dir(
        csv_dir, {"train": [("a", "b"), ("c", "d")], "dev": [("e", "f")], "test": [("g", "h")]}
    )

    for bad in (["0"], ["-1"], ["2", "2"], ["3", "1"]):
        with pytest.raises(SystemExit) as caught:
            prepare_data.main(
                [
                    "--dataset",
                    "synthetic/test",
                    "--csv-dir",
                    str(csv_dir),
                    "--audit",
                    "--subset-sizes",
                    *bad,
                ]
            )
        assert caught.value.code == 2

    with pytest.raises(SystemExit) as caught:
        prepare_data.main(
            ["--dataset", "synthetic/test", "--csv-dir", str(csv_dir), "--subset-sizes", "1", "2"]
        )
    assert caught.value.code == 2

    with pytest.raises(SystemExit) as caught:
        prepare_data.main(
            [
                "--dataset",
                "synthetic/test",
                "--csv-dir",
                str(csv_dir),
                "--audit",
                "--allow-leakage",
                "--subset-sizes",
                "1",
                "2",
            ]
        )
    assert caught.value.code == 2

    with pytest.raises(ValueError, match="exceeds available train rows"):
        prepare_data.main(
            [
                "--dataset",
                "synthetic/test",
                "--csv-dir",
                str(csv_dir),
                "--audit",
                "--subset-sizes",
                "1",
                "3",
                "--output-dir",
                str(tmp_path / "o"),
            ]
        )


def test_local_csv_refuses_official_revision_when_sha256_mismatches(tmp_path, monkeypatch):
    csv_dir = tmp_path / "custom_csv"
    _write_csv_dir(
        csv_dir, {"train": [("a", "b"), ("c", "d")], "dev": [("e", "f")], "test": [("g", "h")]}
    )

    # Arbitrary CSV claiming official revision must fail SHA-256 verification
    with pytest.raises(ValueError, match="Local CSV SHA-256 mismatch"):
        prepare_data.main(
            [
                "--csv-dir",
                str(csv_dir),
                "--revision",
                prepare_data.OFFICIAL_REVISION,
                "--output-dir",
                str(tmp_path / "out1"),
            ]
        )

    # Arbitrary CSV omitting custom --dataset cannot masquerade as official ngxtnhi/ViLexNorm
    with pytest.raises(ValueError, match="use a custom --dataset"):
        prepare_data.main(
            [
                "--csv-dir",
                str(csv_dir),
                "--output-dir",
                str(tmp_path / "out2"),
            ]
        )

    # Custom --dataset claiming arbitrary unverified git SHA must fail
    with pytest.raises(ValueError, match="cannot claim unverified commit revision"):
        prepare_data.main(
            [
                "--dataset",
                "synthetic/custom",
                "--csv-dir",
                str(csv_dir),
                "--revision",
                "b" * 40,
                "--output-dir",
                str(tmp_path / "out3"),
            ]
        )

    # When all 3 CSVs match OFFICIAL_CSV_SHA256, official revision is resolved cleanly
    fake_hashes = {
        name: hashlib.sha256((csv_dir / f"{name}.csv").read_bytes()).hexdigest()
        for name in ("train", "dev", "test")
    }
    monkeypatch.setattr(prepare_data, "OFFICIAL_CSV_SHA256", fake_hashes)
    assert (
        prepare_data.main(
            [
                "--csv-dir",
                str(csv_dir),
                "--revision",
                prepare_data.OFFICIAL_REVISION,
                "--output-dir",
                str(tmp_path / "out_ok"),
                "--max-train",
                "0",
                "--audit",
            ]
        )
        == 0
    )
    m = json.loads((tmp_path / "out_ok" / "manifest.json").read_text(encoding="utf-8"))
    assert m["resolved_revision"] == prepare_data.OFFICIAL_REVISION
    assert m["source_provenance"] == {
        "mode": "local-csv-official-verified",
        "verified_official_csv_sha256": True,
    }


def test_ngxtnhi_github_loader_verifies_sha256_and_revision(tmp_path, monkeypatch):
    import io
    import urllib.request

    with pytest.raises(ValueError, match="full 40-character commit SHA"):
        prepare_data.main(["--revision", "main", "--output-dir", str(tmp_path)])

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda url, timeout=30: FakeResp(b",original,normalized\n0,tampered,tampered\n"),
    )
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_data.main(
            [
                "--revision",
                prepare_data.OFFICIAL_REVISION,
                "--output-dir",
                str(tmp_path / "bad_sha"),
            ]
        )

    custom_rev = "a" * 40
    assert (
        prepare_data.main(
            ["--revision", custom_rev, "--output-dir", str(tmp_path / "ok"), "--max-train", "0"]
        )
        == 0
    )
    m = json.loads((tmp_path / "ok" / "manifest.json").read_text(encoding="utf-8"))
    assert m["dataset_identifier"] == "ngxtnhi/ViLexNorm"
    assert m["resolved_revision"] == custom_rev
    assert "train" in m["source_csv_sha256"]
