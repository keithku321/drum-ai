"""Run Demucs once on one song with full error output."""
import sys
import logging
import shutil
from pathlib import Path

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(message)s")
sys.path.insert(0, "/backend")

work = Path("/tmp/scratch/demucs_work/001_2084")
if work.exists():
    shutil.rmtree(work)

from app.pipeline.separator import separate_drums

try:
    p = separate_drums(
        "/tmp/scratch/benchmark_dataset/001_2084/audio.mp3",
        str(work),
    )
    print("STEM:", p)
except Exception as exc:
    print("ERROR:", repr(exc))
    print("---")
    print(exc)
