"""Convert a recorded rollout video into a looping GIF for GitHub."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import imageio_ffmpeg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    if args.width < 1 or args.fps < 1:
        parser.error("width and fps must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    filters = (
        f"fps={args.fps},scale={args.width}:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a"
    )
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-i", str(args.input), "-filter_complex", filters,
        "-loop", "0", str(args.output),
    ], check=True)


if __name__ == "__main__":
    main()
