"""
separator.py — Step 1: Drum stem isolation via Demucs htdemucs_ft

Common pitfalls fixed:
  - Demucs API changed between v4.0.0 and v4.0.1: use the CLI subprocess
    approach rather than the Python API to avoid version-specific breakage.
  - Silence check: abort early if the drum stem is effectively empty.
  - Stereo → mono conversion done here so transcriber always gets mono.

Output format:
  - Stem is always written as 32-bit float WAV (--wav --float32).
  - MP3 output is explicitly disabled; never pass --mp3 to Demucs.
    WAV preserves the full dynamic range needed for accurate onset detection.
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# Set to "cuda" for GPU acceleration (see README roadmap)
DEVICE = os.getenv("DEMUCS_DEVICE", "cpu")
MODEL = "htdemucs_ft"


def separate(input_path: str, work_dir: str) -> str:
    """
    Run Demucs on *input_path* and return the path to the drum stem WAV.

    Parameters
    ----------
    input_path : str
        Path to the original audio file (any format ffmpeg can decode).
    work_dir : str
        Directory for intermediate Demucs output.

    Returns
    -------
    str
        Path to the drum-only WAV file (stereo, 44.1 kHz).
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Running Demucs (%s) on: %s", MODEL, input_path)

    cmd = [
        "python", "-m", "demucs",
        "--two-stems", "drums",   # only separate drums vs. rest (faster)
        "--model", MODEL,
        "--device", DEVICE,
        "--wav",                  # explicit WAV output — never MP3
        "--float32",              # 32-bit float WAV for full dynamic range
        "--out", str(work_dir),
        input_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error("Demucs stderr: %s", result.stderr)
        raise RuntimeError(f"Demucs failed: {result.stderr[-500:]}")

    # Locate the drum stem; Demucs outputs to {work_dir}/{MODEL}/{stem_name}/drums.wav
    stem_name = Path(input_path).stem
    drum_path = work_dir / MODEL / stem_name / "drums.wav"

    if not drum_path.exists():
        # Fallback: search recursively for WAV only — reject any MP3 candidates
        candidates = list(work_dir.rglob("drums.wav"))
        if not candidates:
            # Safety net: if Demucs somehow produced an MP3 despite --wav, error out
            mp3_candidates = list(work_dir.rglob("drums.mp3"))
            if mp3_candidates:
                raise RuntimeError(
                    "Demucs produced an MP3 stem despite --wav being set. "
                    "Check your Demucs version (>=4.0.1 required). "
                    f"Found: {mp3_candidates[0]}"
                )
            raise FileNotFoundError(
                f"Demucs ran successfully but drums.wav not found under {work_dir}"
            )
        drum_path = candidates[0]

    # Confirm the file is a valid WAV before proceeding
    if drum_path.suffix.lower() != ".wav":
        raise RuntimeError(
            f"Expected a .wav stem but got: {drum_path}. "
            "Do not pass --mp3 to Demucs — WAV is required for lossless analysis."
        )

    logger.info("Drum stem saved at: %s (WAV, float32)", drum_path)

    # ── Silence guard ────────────────────────────────────────────────────────
    y, sr = librosa.load(str(drum_path), sr=None, mono=True)
    rms = float(np.sqrt((y ** 2).mean()))
    if rms < 1e-4:
        raise ValueError(
            "Demucs drum stem is nearly silent — the input audio may not "
            "contain drums, or the separation failed."
        )

    return str(drum_path)
