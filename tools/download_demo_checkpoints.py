"""Download the published demo checkpoints and verify their SHA-256 hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", choices=("stackcube", "pusht", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).resolve().parents[1] / "docs/assets/demos.json").read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in manifest["demos"].items():
        if args.demo not in ("all", name):
            continue
        target = args.output_dir / spec["checkpoint"]
        if target.exists():
            if sha256(target) != spec["sha256"]:
                raise ValueError(f"Existing file has an unexpected checksum: {target}")
            print(f"Verified existing {target}")
            continue
        url = (
            "https://github.com/Atarilab/DA_MDP_pytorch/releases/download/"
            f"{manifest['release']}/{spec['checkpoint']}"
        )
        temporary = target.with_suffix(".download")
        try:
            with urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            if sha256(temporary) != spec["sha256"]:
                raise ValueError(f"Downloaded checkpoint checksum failed: {target.name}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Downloaded and verified {target}")


if __name__ == "__main__":
    main()
