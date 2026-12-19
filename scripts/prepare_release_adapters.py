"""Build verified adapter-only ZIPs from the original private training bundles."""

from __future__ import annotations

import argparse
from pathlib import Path

from vietnorm_qlora.release_adapters import load_spec, prepare_release_assets, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if args.output_dir.resolve().is_relative_to(repo):
        parser.error("Choose an output directory outside the repository.")
    for path in prepare_release_assets(args.bundles_dir, args.output_dir, load_spec(repo)):
        print(f"{path.name}  {path.stat().st_size} B  SHA-256={sha256_file(path)}")


if __name__ == "__main__":
    main()
