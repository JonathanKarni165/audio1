"""Convert .m4a files to .mp3 (requires ffmpeg).

Usage:
    python convert_to_mp3.py                 # every .m4a in raw_audio_files/
    python convert_to_mp3.py a.m4a b.opus    # only the given files
"""
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
INPUT_DIR = BASE / "raw_audio_files"
OUTPUT_DIR = BASE / "mp3_files"


def convert(src: Path) -> None:
    dst = OUTPUT_DIR / f"{src.stem}.mp3"
    if dst.exists():
        print(f"Skipped (already exists): {dst.name}")
        return
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(src),
         "-vn", "-c:a", "libmp3lame", "-q:a", "2", str(dst)],
        check=True,
    )
    print(f"Converted: {src.name} -> {dst.name}")


if __name__ == "__main__":
    files = [Path(a) for a in sys.argv[1:]] or sorted(INPUT_DIR.glob("*.m4a"))
    if not files:
        sys.exit(f"No .m4a files found in {INPUT_DIR}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    for f in files:
        convert(f)
