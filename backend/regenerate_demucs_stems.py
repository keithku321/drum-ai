"""
regenerate_demucs_stems.py — Re-separate all 30 benchmark songs with Demucs.

Writes stems to /tmp/scratch/benchmark_dataset/benchmark_results/py3_rule/stems/{slug}/drums.wav
to match the layout that eval_crnn.py and build_combined_training.py expect.

Run inside container:
  cd /backend && python3 regenerate_demucs_stems.py
"""
import sys
import logging
import shutil
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BENCH_ROOT = Path("/tmp/scratch/benchmark_dataset")
STEMS_DIR  = BENCH_ROOT / "benchmark_results/py3_rule/stems"
WORK_DIR   = Path("/tmp/scratch/demucs_work")

sys.path.insert(0, "/backend")
from app.pipeline.separator import separate_drums

STEMS_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

song_dirs = sorted(d for d in BENCH_ROOT.iterdir() if d.is_dir() and d.name != "benchmark_results")

log.info("Found %d benchmark songs", len(song_dirs))
t0 = time.time()

for i, song_dir in enumerate(song_dirs, 1):
    slug = song_dir.name
    audio_path = song_dir / "audio.mp3"
    out_dir = STEMS_DIR / slug
    target_drum = out_dir / "drums.wav"

    if target_drum.exists():
        log.info("[%d/%d] %s  — stem already exists, skipping", i, len(song_dirs), slug)
        continue

    if not audio_path.exists():
        log.warning("[%d/%d] %s  — no audio.mp3, skipping", i, len(song_dirs), slug)
        continue

    out_dir.mkdir(parents=True, exist_ok=True)
    song_work = WORK_DIR / slug
    song_work.mkdir(parents=True, exist_ok=True)

    log.info("[%d/%d] %s  — separating…", i, len(song_dirs), slug)
    try:
        stem_path = separate_drums(str(audio_path), str(song_work))
    except Exception as exc:
        log.error("  FAILED on %s: %s", slug, exc)
        continue

    # Copy / move the drum stem to its canonical location
    shutil.copy2(stem_path, target_drum)
    log.info("  ✓ wrote %s", target_drum)

elapsed = time.time() - t0
log.info("Done in %.1fs. Stems in %s", elapsed, STEMS_DIR)
