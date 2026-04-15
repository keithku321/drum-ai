"""Step 1: isolate a lossless drum stem with Demucs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np


def _find_drum_stem(output_dir: Path, track_name: str, model_name: str) -> Path | None:
    candidates = [
        output_dir / model_name / track_name / "drums.wav",
        output_dir / track_name / "drums.wav",
        output_dir / "drums.wav",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    for candidate in output_dir.glob("**/drums.wav"):
        if candidate.is_file():
            return candidate

    return None


def _prepare_demucs_input(input_file: Path, out_dir: Path) -> Path:
    if input_file.suffix.lower() == ".wav":
        return input_file

    prepared = out_dir / f"{input_file.stem}__demucs_input.wav"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_file),
        "-vn",
        "-acodec",
        "pcm_s16le",
        str(prepared),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0 or not prepared.is_file():
        raise RuntimeError(
            "FFmpeg failed to prepare a WAV input for Demucs.\n"
            f"stdout:\n{result.stdout[-3000:]}\n"
            f"stderr:\n{result.stderr[-3000:]}"
        )

    return prepared


def separate_drums(input_path: str, output_dir: str) -> str:
    input_file = Path(input_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Skip Demucs if a drum stem already exists in this directory
    for _model in ["htdemucs", "htdemucs_ft", ""]:
        _stem_name = input_file.stem + "__demucs_input"
        _existing = _find_drum_stem(out_dir, _stem_name, _model)
        if _existing is not None:
            return str(_existing)
        _existing = _find_drum_stem(out_dir, input_file.stem, _model)
        if _existing is not None:
            return str(_existing)

    demucs_input = _prepare_demucs_input(input_file, out_dir)

    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False

    model_name = os.getenv("DEMUCS_MODEL") or ("htdemucs_ft" if has_cuda else "htdemucs")
    device = os.getenv("DEMUCS_DEVICE") or ("cuda" if has_cuda else "cpu")

    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "--name",
        model_name,
        "--device",
        device,
        "--out",
        str(out_dir),
        "--shifts",
        "1",
        "--two-stems",
        "drums",
        "--float32",
        str(demucs_input),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    if result.returncode != 0:
        raise RuntimeError(
            "Demucs failed with code "
            f"{result.returncode}\n"
            f"stdout:\n{result.stdout[-3000:]}\n"
            f"stderr:\n{result.stderr[-3000:]}"
        )

    drum_path = _find_drum_stem(out_dir, demucs_input.stem, model_name)
    if drum_path is None:
        mp3_candidates = [str(path.relative_to(out_dir)) for path in out_dir.glob("**/drums.mp3")]
        wav_candidates = [str(path.relative_to(out_dir)) for path in out_dir.glob("**/drums.wav")]
        raise FileNotFoundError(
            "Drum stem not found.\n"
            f"Expected WAV output for {model_name}/{demucs_input.stem}/drums.wav\n"
            f"WAV candidates: {wav_candidates}\n"
            f"MP3 candidates: {mp3_candidates}"
        )

    if drum_path.suffix.lower() != ".wav":
        raise RuntimeError(f"Expected a WAV drum stem, got {drum_path}")

    y, _ = librosa.load(str(drum_path), sr=None, mono=True)
    rms = float(np.sqrt(np.mean(y**2))) if y.size else 0.0
    if rms < 1e-4:
        raise ValueError(
            "Demucs drum stem is nearly silent. The source may have little drum content "
            "or separation may have failed."
        )

    return str(drum_path)


def get_audio_info(audio_path: str) -> dict:
    import soundfile as sf

    info = sf.info(audio_path)
    return {
        "sample_rate": info.samplerate,
        "duration_sec": float(info.duration),
        "channels": info.channels,
    }
