"""Cut each recording into 11 numbered word chunks (requires ffmpeg).

Times are (start, end) in seconds, including the silence around each word.
They were set by hand from the waveforms so clicks between words are left out.
Usage:
  python cut_words.py               # all speakers
  python cut_words.py gilad roei    # only these speakers

Output (existing chunks are overwritten):
  chunks/<NN>_<speaker>/<01..11>.mp3      original sample rate
  chunks_16k/<NN>_<speaker>/<01..11>.wav  16 kHz mono, 16-bit
"""
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
INPUT_DIR = BASE / "raw_audio_files"
OUTPUT_DIR = BASE / "chunks"
OUTPUT_16K_DIR = BASE / "chunks_16k"
FADE = 0.005  # tiny fade so the cuts themselves don't click

# speaker: (recording, cuts). The order sets the folder number, so add new speakers last.
CUTS = {
    "Itay": ("איתי.m4a", [
        (0.30, 1.35), (1.36, 2.30), (2.50, 3.60), (3.65, 4.80),
        (4.88, 5.80), (5.90, 7.10), (7.20, 8.35), (8.50, 9.45),
        (9.60, 10.65), (10.88, 11.75), (11.90, 12.85)]),
    "yonatan": ("יונתן.m4a", [
        (0.72, 1.75), (1.82, 2.80), (3.00, 4.05), (4.12, 5.22),
        (5.40, 6.35), (6.40, 7.55), (7.62, 8.65), (8.80, 9.80),
        (9.90, 10.95), (11.20, 12.15), (12.45, 13.45)]),
    "chen": ("WhatsApp Audio 2026-12-29 at 18.17.17.opus", [
        (1.57, 2.46), (2.80, 3.75), (3.88, 4.95), (5.10, 6.20),
        (6.65, 7.42), (7.72, 8.75), (9.03, 10.05), (10.37, 11.30),
        (11.80, 12.70), (13.25, 14.20), (14.58, 15.65)]),
    "maayan": ("WhatsApp Audio 2026-12-29 at 18.19.20.opus", [
        (1.43, 2.65), (3.75, 4.95), (6.10, 7.20), (8.25, 9.60),
        (11.28, 12.45), (13.15, 14.41), (15.77, 16.95), (18.30, 19.50),
        (20.82, 22.05), (23.42, 24.55), (26.10, 27.20)]),
    "gilad": ("WhatsApp Audio 2026-12-29 at 19.34.48.opus", [
        (1.96, 2.78), (3.08, 3.80), (4.40, 5.32), (5.66, 6.50),
        (7.00, 7.95), (8.25, 9.28), (9.72, 10.70), (11.08, 12.18),
        (12.40, 13.37), (14.07, 15.08), (15.78, 16.85)]),
    "roei": ("WhatsApp Audio 2026-12-29 at 18.40.11.opus", [
        (0.46, 1.45), (2.00, 2.98), (3.30, 4.42), (4.92, 5.92),
        (6.35, 7.35), (7.45, 8.50), (9.06, 10.04), (10.72, 11.72),
        (12.25, 13.30), (13.92, 15.05), (15.37, 16.30)]),
    "daniel": ("דניאל.opus", [
        (0.50, 1.62), (1.63, 2.78), (2.80, 3.88), (3.90, 5.05),
        (5.18, 6.22), (6.23, 7.40), (7.47, 8.65), (8.68, 9.82),
        (9.83, 11.08), (11.20, 12.28), (12.61, 13.70)]),
    "yael": ("יעל.opus", [
        (0.43, 1.42), (1.46, 2.45), (2.46, 3.53), (3.54, 4.62),
        (4.69, 5.55), (5.56, 6.52), (6.55, 7.58), (7.59, 8.55),
        (8.56, 9.53), (9.60, 10.50), (11.07, 12.00)]),
    "inbal": ("ענבל.opus", [
        (0.65, 1.60), (1.76, 2.52), (2.72, 3.68), (3.70, 4.70),
        (4.88, 5.75), (5.80, 6.74), (6.97, 7.86), (8.05, 9.00),
        (9.06, 10.15), (10.17, 11.00), (11.06, 11.77)]),
}

only = sys.argv[1:]
unknown = set(only) - set(CUTS)
if unknown:
    sys.exit(f"Unknown speaker(s): {', '.join(sorted(unknown))}. Choose from: {', '.join(CUTS)}")

for n, (speaker, (name, cuts)) in enumerate(CUTS.items(), 1):
    if only and speaker not in only:
        continue
    assert len(cuts) == 11, name
    assert all(a[1] <= b[0] for a, b in zip(cuts, cuts[1:])), f"overlap: {name}"
    src = INPUT_DIR / name
    out = OUTPUT_DIR / f"{n:02d}_{speaker}"
    out_16k = OUTPUT_16K_DIR / out.name
    out.mkdir(parents=True, exist_ok=True)
    out_16k.mkdir(parents=True, exist_ok=True)
    for i, (start, end) in enumerate(cuts, 1):
        length = end - start
        af = (f"atrim={start}:{end},asetpts=PTS-STARTPTS,"
              f"afade=in:d={FADE},afade=out:st={length - FADE:.3f}:d={FADE}")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-vn",
             "-af", af, "-c:a", "libmp3lame", "-q:a", "2", str(out / f"{i:02d}.mp3")],
            check=True)
        # aresample low-pass filters below 8 kHz (anti-aliasing), then resamples
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-vn",
             "-af", af + ",aresample=16000", "-ac", "1", "-c:a", "pcm_s16le",
             str(out_16k / f"{i:02d}.wav")],
            check=True)
    print(f"{out.name}: {len(cuts)} chunks")
