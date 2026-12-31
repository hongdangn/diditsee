"""Check a local weights file against the release's pinned public snapshots."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

SHA256 = {
    "sico": "e6387662a189dab15478ea3c4185cb4bda4ae8f7cd347d3b814a4a1bfd575281",
    "lfm3": "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330",
    "minicpm": "8c4921ac83182c85190ad10c3aeb118d51e385d2d98ec13b88b514bbf6cac002",
    "lfm3vl": "a9bb8b1c159c9d6c3007bc1c7ad8018b599f759d97da2701714e37426283e131",
    "smolvlm2": "dcc8f4c00d30d70bb3028a1bfc373e1b1972e25919f8788183cae4ae72431ce2",
    "florence": "62f3e696da74f8869a68ddb529a9b3e14eb25b21c592cb3dea6179bf944df6a0",
    "llava": "07b3362c3412de79baf2379e44e5b0b2a8f4b965ebebd11d7b5b3eb4450fe96e",
    "internvl": "11effd1da2fc0929957d56de4129d1e7d2aed044ea878d40bf83e95b63d38b39",
    "qwen3vl": "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0",
    "qwen": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias", choices=SHA256)
    parser.add_argument("snapshot", type=Path, help="Snapshot directory or exact safetensors file")
    args = parser.parse_args()
    file = args.snapshot
    if file.is_dir():
        name = (
            "model.safetensors-00001-of-00001.safetensors"
            if args.alias == "qwen"
            else "model.safetensors"
        )
        file = file / name
    digest = hashlib.sha256()
    try:
        with file.open("rb") as handle:
            for block in iter(lambda: handle.read(4 << 20), b""):
                digest.update(block)
    except OSError as err:
        parser.error(str(err))
    if digest.hexdigest() != SHA256[args.alias]:
        parser.error(
            f"Digest mismatch for {args.alias}. Expected {SHA256[args.alias]}, got {digest.hexdigest()}"
        )
    print(args.alias, digest.hexdigest(), "OK")


if __name__ == "__main__":
    main()
