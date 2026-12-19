"""Prepare and retrieve the three locked adapter-only release assets (no GPU required)."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .demo import load_locked_demo_spec

RELEASE_TAG = "v0.1.1"
RELEASE_URL = f"https://github.com/1xAugust/vietnorm-qlora/releases/download/{RELEASE_TAG}"
SIZES = (1000, 3000, 5000)
FILES = {
    "adapter_config.json": ("adapter_config_json_sha256", 64 * 1024),
    "adapter_model.safetensors": ("adapter_model_safetensors_sha256", 100 * 1024**2),
}
MAX_DOWNLOAD = 128 * 1024**2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_files(directory: Path, entry: Mapping[str, Any]) -> None:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Invalid adapter directory: {directory}")
    if {p.name for p in directory.iterdir()} != set(FILES):
        raise ValueError(f"Unexpected files in adapter directory: {directory}")
    for name, (key, limit) in FILES.items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
            raise ValueError(f"Invalid adapter file: {name}")
        if sha256_file(path) != entry[key].lower():
            raise ValueError(f"SHA-256 mismatch: {name}")


def _extract(
    archive: Path, directory: Path, entry: Mapping[str, Any], *, original_bundle: bool
) -> None:
    """Read only exact allowlisted members; never extract arbitrary archive paths."""
    if original_bundle and sha256_file(archive) != entry["bundle_zip_sha256"].lower():
        raise ValueError(f"Original bundle SHA-256 mismatch: {archive.name}")
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if not original_bundle and (
            len(infos) != len(FILES) or {info.filename for info in infos} != set(FILES)
        ):
            raise ValueError("Release ZIP must contain exactly the two adapter files")
        for name, (_, limit) in FILES.items():
            matches = [
                info
                for info in infos
                if (
                    info.filename.endswith(f"/selected_adapter/{name}")
                    if original_bundle
                    else info.filename == name
                )
            ]
            if len(matches) != 1 or matches[0].file_size > limit or matches[0].is_dir():
                raise ValueError(f"Missing, duplicate or oversized adapter member: {name}")
            with zf.open(matches[0]) as source, (directory / name).open("wb") as target:
                shutil.copyfileobj(source, target, length=1024**2)
    _verify_files(directory, entry)


def install_adapter(
    archive: Path,
    root: Path,
    size: int,
    spec: Mapping[str, Any],
    *,
    original_bundle: bool = False,
) -> Path:
    if size not in SIZES:
        raise ValueError(f"Unsupported subset: {size}")
    entry = spec["registry"]["adapters"][str(size)]
    root.mkdir(parents=True, exist_ok=True)
    target = root / str(size)
    # Verify the new archive even if the matching adapter was already installed.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        extracted = Path(tmp) / "adapter"
        extracted.mkdir()
        _extract(archive, extracted, entry, original_bundle=original_bundle)
        if target.exists() or target.is_symlink():
            _verify_files(target, entry)
        else:
            extracted.rename(target)
    return target


def prepare_release_assets(bundles: Path, output: Path, spec: Mapping[str, Any]) -> list[Path]:
    """Locate original bundles by locked checksum and write only selected adapter bytes."""
    candidates = list(bundles.glob("t4-qlora-*_complete_bundle*.zip"))
    by_hash = {sha256_file(p): p for p in candidates if p.is_file() and not p.is_symlink()}
    selected = {
        size: by_hash.get(spec["registry"]["adapters"][str(size)]["bundle_zip_sha256"].lower())
        for size in SIZES
    }
    if any(archive is None for archive in selected.values()):
        missing = [size for size, archive in selected.items() if archive is None]
        raise ValueError(f"Missing original verified ZIP bundle(s): {missing}")
    output.mkdir(parents=True, exist_ok=True)
    assets = [output / f"adapter_{size}.zip" for size in SIZES]
    if any(p.exists() or p.is_symlink() for p in assets):
        raise FileExistsError("Output adapter ZIP exists; use a fresh output directory.")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        for size, asset_path in zip(SIZES, assets, strict=True):
            source = selected[size]
            assert source is not None
            directory = install_adapter(source, staging, size, spec, original_bundle=True)
            with zipfile.ZipFile(
                staging / asset_path.name, "w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                for name in sorted(FILES):
                    zf.write(directory / name, arcname=name)
            install_adapter(staging / asset_path.name, staging / "checked", size, spec)
        for asset_path in assets:
            (staging / asset_path.name).rename(asset_path)
    return assets


def _download(url: str, target: Path) -> None:
    # No credentials or user-supplied remote URLs; TLS verification stays enabled.
    with urllib.request.urlopen(url, timeout=90) as response, target.open("wb") as out:
        total = 0
        for chunk in iter(lambda: response.read(1024**2), b""):
            total += len(chunk)
            if total > MAX_DOWNLOAD:
                raise ValueError("Release adapter ZIP exceeds download size limit")
            out.write(chunk)


def download_release_adapters(root: Path, spec: Mapping[str, Any]) -> list[Path]:
    """Download all three locked adapters. Fail explicitly if a required asset is absent."""
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for size in SIZES:
        target = root / str(size)
        entry = spec["registry"]["adapters"][str(size)]
        if target.exists() or target.is_symlink():
            _verify_files(target, entry)
            paths.append(target)
            continue
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            name = f"adapter_{size}.zip"
            archive = Path(tmp) / name
            print(f"Downloading {name} ({RELEASE_TAG}) ...", flush=True)
            _download(f"{RELEASE_URL}/{name}", archive)
            paths.append(install_adapter(archive, root, size, spec))
    return paths


def load_spec(repo: Path) -> dict[str, Any]:
    benchmark = repo / "benchmarks/v1-l4"
    return load_locked_demo_spec(
        benchmark / "benchmark_manifest.json", benchmark / "selected_adapters_1k_3k_5k.json"
    )
