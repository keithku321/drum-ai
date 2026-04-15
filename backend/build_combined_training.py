"""
build_combined_training.py — Rebuild /tmp/scratch/combined_training.

Sources:
  • Benchmark stems:  /tmp/scratch/benchmark_dataset/benchmark_results/py3_rule/stems/{slug}/drums.wav
  • Benchmark GTs:    /tmp/scratch/benchmark_dataset/{slug}/ground_truth.json
  • ENST:             /tmp/scratch/enst_raw/drummer_{1,2,3}/{stem}.wav  +  {stem}.txt

ENST layout notes:
  - Files are FLAT inside drummer_N/ (no audio/annotation subfolders).
  - drummer_N/accompaniment/ contains mixes with non-drum audio — SKIPPED.
  - Top-level accompaniment_all_drummers*/ and problematic_drummer_*/ folders — SKIPPED.
  - Noise files like *.onsets.sf.txt, *.bpm.gt — automatically ignored because
    they don't have a matching *.wav with the same stem.

Run inside container:
  cd /backend && python3 build_combined_training.py
"""
import os
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BENCH_ROOT       = Path("/tmp/scratch/benchmark_dataset")
BENCH_STEMS_ROOT = BENCH_ROOT / "benchmark_results/py3_rule/stems"
ENST_ROOT        = Path("/tmp/scratch/enst_raw")
OUT_DIR          = Path("/tmp/scratch/combined_training")

# ── Clean existing output ────────────────────────────────────────────────────
if OUT_DIR.exists():
    log.info("Cleaning existing %s", OUT_DIR)
    for f in OUT_DIR.iterdir():
        if f.is_symlink() or f.is_file():
            f.unlink()
else:
    OUT_DIR.mkdir(parents=True)

# ── 1. Benchmark songs ────────────────────────────────────────────────────────

bench_count = 0
bench_missing = []
for song_dir in sorted(BENCH_ROOT.iterdir()):
    if not song_dir.is_dir():
        continue
    slug = song_dir.name
    if slug == "benchmark_results":
        continue

    drum_stem = BENCH_STEMS_ROOT / slug / "drums.wav"
    gt_path   = song_dir / "ground_truth.json"

    if not drum_stem.exists():
        bench_missing.append(slug)
        continue
    if not gt_path.exists():
        log.warning("SKIP %s — no ground_truth.json", slug)
        continue

    os.symlink(drum_stem, OUT_DIR / f"bench_{slug}.wav")
    os.symlink(gt_path,   OUT_DIR / f"bench_{slug}.json")
    bench_count += 1

log.info("Linked %d benchmark songs.", bench_count)
if bench_missing:
    log.warning("Missing benchmark stems for %d songs: %s",
                len(bench_missing), ", ".join(bench_missing[:5])
                + ("…" if len(bench_missing) > 5 else ""))
    log.warning("Run regenerate_demucs_stems.py to create them.")

# ── 2. ENST songs — only clean drummer folders ────────────────────────────────

enst_count = 0
if not ENST_ROOT.exists():
    log.warning("ENST_ROOT %s missing — skipping ENST songs.", ENST_ROOT)
else:
    drummer_dirs = [ENST_ROOT / f"drummer_{i}" for i in (1, 2, 3)]
    drummer_dirs = [d for d in drummer_dirs if d.is_dir()]
    log.info("Found ENST drummer folders: %s", [d.name for d in drummer_dirs])

    for drummer_dir in drummer_dirs:
        # Walk only immediate files (NOT into subfolders like 'accompaniment/')
        drummer = drummer_dir.name
        for wav_path in sorted(drummer_dir.glob("*.wav")):
            # Exact-stem match: 036_phrase_...wav  →  036_phrase_...txt
            # (This naturally excludes *.onsets.sf.txt etc.)
            txt_path = wav_path.with_suffix(".txt")
            if not txt_path.exists():
                continue

            stem = wav_path.stem  # e.g. 036_phrase_disco_simple_slow_sticks
            dst_name = f"enst_{drummer}_{stem}"[:180]

            dst_wav = OUT_DIR / f"{dst_name}.wav"
            dst_txt = OUT_DIR / f"{dst_name}.txt"
            if dst_wav.exists():
                continue

            os.symlink(wav_path, dst_wav)
            os.symlink(txt_path, dst_txt)
            enst_count += 1

log.info("Linked %d ENST songs.", enst_count)
total = len(list(OUT_DIR.iterdir()))
log.info("Total files in %s: %d  (%d pairs)", OUT_DIR, total, total // 2)
