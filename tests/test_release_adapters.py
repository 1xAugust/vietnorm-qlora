"""CPU tests for release packaging, checksum gates and download behavior."""

import hashlib
import zipfile

import pytest

from vietnorm_qlora import release_adapters as ra


@pytest.fixture
def adapter_spec(tmp_path):
    folder = tmp_path / "bundles"
    folder.mkdir()
    entries = {}
    for size in ra.SIZES:
        config = f'{{"r": {size}}}'.encode()
        weights = f"synthetic-{size}".encode()
        archive = folder / f"t4-qlora-{size}_complete_bundle.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("run/selected_adapter/adapter_config.json", config)
            zf.writestr("run/selected_adapter/adapter_model.safetensors", weights)
            zf.writestr("run/checkpoint/adapter_config.json", b"not selected")
            zf.writestr("private.jsonl", b"synthetic forbidden member")
        entries[str(size)] = {
            "bundle_zip_sha256": ra.sha256_file(archive),
            "adapter_model_safetensors_sha256": hashlib.sha256(weights).hexdigest(),
            "adapter_config_json_sha256": hashlib.sha256(config).hexdigest(),
        }
    return folder, {"registry": {"adapters": entries}}


def test_release_packaging_filters_and_downloads_all(adapter_spec, tmp_path, monkeypatch):
    folder, spec = adapter_spec
    assets = ra.prepare_release_assets(folder, tmp_path / "assets", spec)
    assert len(assets) == 3
    for asset in assets:
        with zipfile.ZipFile(asset) as zf:
            assert sorted(zf.namelist()) == sorted(ra.FILES)
    expected = {f"{ra.RELEASE_URL}/{p.name}": p for p in assets}

    def fake_download(url, target):
        target.write_bytes(expected.pop(url).read_bytes())

    monkeypatch.setattr(ra, "_download", fake_download)
    root = tmp_path / "loaded"
    paths = ra.download_release_adapters(root, spec)
    assert paths == [root / str(size) for size in ra.SIZES]
    assert not expected
    assert ra.download_release_adapters(root, spec) == paths  # verified cache
    with pytest.raises(FileExistsError):
        ra.prepare_release_assets(folder, tmp_path / "assets", spec)


def test_release_rejects_modified_original_missing_extra_and_tampered(adapter_spec, tmp_path):
    folder, spec = adapter_spec
    source = folder / "t4-qlora-1000_complete_bundle.zip"
    with zipfile.ZipFile(source, "a") as zf:
        zf.writestr("junk", b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        ra.install_adapter(source, tmp_path / "out", 1000, spec, original_bundle=True)
    with pytest.raises(ValueError, match="Missing original"):
        ra.prepare_release_assets(folder, tmp_path / "assets", spec)

    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("adapter_config.json", b'{"r": 1000}')
        zf.writestr("adapter_model.safetensors", b"synthetic-1000")
        zf.writestr("../evil.txt", b"evil")
    with pytest.raises(ValueError, match="exactly"):
        ra.install_adapter(archive, tmp_path / "out", 1000, spec)
    assert not (tmp_path / "evil.txt").exists()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("adapter_config.json", b'{"r": 1000}')
        zf.writestr("adapter_model.safetensors", b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        ra.install_adapter(archive, tmp_path / "out", 1000, spec)
    assert not (tmp_path / "out/1000").exists()


def test_release_download_failure_is_not_silently_ignored(adapter_spec, tmp_path, monkeypatch):
    _, spec = adapter_spec

    def failing_download(url, target):
        raise OSError("missing release")

    monkeypatch.setattr(ra, "_download", failing_download)
    with pytest.raises(OSError, match="missing release"):
        ra.download_release_adapters(tmp_path / "loaded", spec)


def test_release_notebook_defaults_to_verified_download():
    import json
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "notebooks/vietnorm_qlora_t4_gradio_demo.ipynb"
    sources = "\n".join(
        "".join(cell["source"])
        for cell in json.loads(p.read_text(encoding="utf-8"))["cells"]
        if cell["cell_type"] == "code"
    )
    assert 'ADAPTER_MODE = "release"' in sources
    assert "download_release_adapters(ADAPTERS_ROOT, locked_spec)" in sources
    assert ra.RELEASE_TAG in sources
    assert 'verified["verified_adapters"] != list(SIZES)' in sources
    assert "ALLOW_PUBLIC_SHARE = False" in sources
