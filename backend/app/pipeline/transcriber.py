"""Step 2: multi-label drum transcription."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np

logger = logging.getLogger(__name__)

SR = 22_050
N_FFT = 2_048
HOP = 256
MIN_EVENT_GAP_SEC = 0.030
HIHAT_DECAY_FRAMES = 12

THRESHOLDS: Dict[str, float] = {
    "kick": 0.30,
    "snare": 0.22,
    "rim": 0.20,
    "hihat": 0.25,
    "cymbal": 0.30,
    "tom_hi": 0.16,
    "tom_mid": 0.16,
    "tom_lo": 0.13,
}

INSTRUMENTS: Dict[str, Dict[str, object]] = {
    "kick": {"label": "Kick", "midi_note": 36, "color": "#E85D24"},
    "snare": {"label": "Snare", "midi_note": 38, "color": "#3B8BD4"},
    "rim": {"label": "Rim / X-Stk", "midi_note": 37, "color": "#5DADE2"},
    "hihat_closed": {"label": "HH Closed", "midi_note": 42, "color": "#2ECC71"},
    "hihat_open": {"label": "HH Open", "midi_note": 46, "color": "#27AE60"},
    "crash": {"label": "Crash", "midi_note": 49, "color": "#9B59B6"},
    "ride": {"label": "Ride", "midi_note": 51, "color": "#8E44AD"},
    "tom_hi": {"label": "Tom Hi", "midi_note": 48, "color": "#F39C12"},
    "tom_mid": {"label": "Tom Mid", "midi_note": 45, "color": "#E67E22"},
    "tom_lo": {"label": "Tom Lo", "midi_note": 41, "color": "#D35400"},
}

DRUM_PROFILES = {
    key: {"label": str(value["label"]), "midi_note": int(value["midi_note"])}
    for key, value in INSTRUMENTS.items()
}

FREQ_BANDS = {
    "kick_sub": (40, 200),
    "tom_lo_band": (55, 200),
    "tom_mid_band": (100, 400),
    "snare_body": (150, 600),
    "tom_hi_band": (200, 700),
    "rim_band": (700, 2500),
    "snare_crack": (1500, 5000),
    "hihat_lo": (5000, 10_000),
    "cymbal": (10_000, SR // 2 - 1),
}

INSTRUMENT_VELOCITY_BAND = {
    "kick": "kick_sub",
    "snare": "snare_body",
    "rim": "rim_band",
    "hihat_closed": "hihat_lo",
    "hihat_open": "hihat_lo",
    "crash": "cymbal",
    "ride": "cymbal",
    "tom_hi": "tom_hi_band",
    "tom_mid": "tom_mid_band",
    "tom_lo": "tom_lo_band",
}


@dataclass
class DrumEvent:
    instrument: str
    time_sec: float
    velocity: int
    confidence: float
    duration_sec: float = 0.05
    id: str = field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:8]}")


def detect_bpm_and_beats(audio_path: str) -> Tuple[float, np.ndarray]:
    try:
        import madmom

        proc = madmom.features.beats.RNNBeatProcessor()
        activation = proc(audio_path)
        tracker = madmom.features.beats.BeatTrackingProcessor(fps=100)
        beats = np.asarray(tracker(activation), dtype=float)
        if len(beats) > 1:
            bpm = float(60.0 / np.median(np.diff(beats)))
        else:
            bpm = 120.0
        return bpm, beats
    except Exception as exc:
        logger.warning("madmom BPM estimation failed (%s); falling back to librosa.", exc)
        y, sr = librosa.load(audio_path, sr=44_100, mono=True)
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        beats = librosa.frames_to_time(beat_frames, sr=sr)
        tempo_value = float(np.asarray(tempo).reshape(-1)[0]) if np.size(tempo) else 120.0
        return tempo_value, np.asarray(beats, dtype=float)


def _band_energy(S_power: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    mask = (freqs >= lo) & (freqs <= hi)
    if not mask.any():
        return np.zeros(S_power.shape[1])
    return S_power[mask, :].sum(axis=0)


def _adaptive_threshold(strength: np.ndarray, window_frames: int = 75, k: float = 1.8) -> np.ndarray:
    n = len(strength)
    threshold = np.zeros(n)
    half = window_frames // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half)
        segment = strength[lo:hi]
        threshold[i] = np.median(segment) + k * segment.std()
    return threshold


def _peak_pick(
    strength: np.ndarray,
    threshold: np.ndarray,
    pre_max: int = 3,
    post_max: int = 3,
    pre_avg: int = 7,
    post_avg: int = 7,
) -> np.ndarray:
    peaks = []
    for i in range(pre_max, len(strength) - post_max):
        window = strength[max(0, i - pre_max) : i + post_max + 1]
        if strength[i] < window.max():
            continue
        avg_window = strength[max(0, i - pre_avg) : i + post_avg + 1]
        if strength[i] < avg_window.mean():
            continue
        if strength[i] <= threshold[i]:
            continue
        peaks.append(i)
    return np.asarray(peaks, dtype=int)


def _peak_confidence(strength: np.ndarray, frame: int, window: int = 15) -> float:
    lo = max(0, frame - window)
    hi = min(len(strength), frame + window)
    local = strength[lo:hi]
    baseline = np.median(local)
    peak_val = strength[frame]
    span = local.max() - baseline
    if span < 1e-6:
        return 0.5
    return float(np.clip((peak_val - baseline) / span, 0.0, 1.0))


def _energy_to_velocity(energy_db: float, min_db: float = -60.0, max_db: float = 0.0) -> int:
    t = (energy_db - min_db) / (max_db - min_db)
    return int(40 + float(np.clip(t, 0.0, 1.0)) * (127 - 40))


def _frame_to_time(frame: int) -> float:
    return (frame * HOP) / SR


def _hihat_is_open(S_power: np.ndarray, freqs: np.ndarray, onset_frame: int) -> bool:
    hi_mask = freqs >= 8000
    if not hi_mask.any():
        return False

    start = onset_frame
    end = min(onset_frame + HIHAT_DECAY_FRAMES, S_power.shape[1])
    if end <= start + 2:
        return False

    hi_energy = S_power[hi_mask, start:end].sum(axis=0)
    if hi_energy[0] < 1e-10:
        return False
    return bool((hi_energy[-1] / hi_energy[0]) > 0.25)


def _merge_duplicate_events(events: List[DrumEvent]) -> List[DrumEvent]:
    if not events:
        return events

    events_sorted = sorted(events, key=lambda e: (e.instrument, e.time_sec))
    merged: List[DrumEvent] = []
    for event in events_sorted:
        if not merged or event.instrument != merged[-1].instrument:
            merged.append(event)
            continue
        previous = merged[-1]
        if event.time_sec - previous.time_sec < MIN_EVENT_GAP_SEC:
            if event.confidence > previous.confidence:
                merged[-1] = event
        else:
            merged.append(event)
    return sorted(merged, key=lambda e: e.time_sec)


def _classify_onset_multi(
    S_power: np.ndarray,
    freqs: np.ndarray,
    frame: int,
    band_strengths: Dict[str, np.ndarray],
) -> List[Tuple[str, float]]:
    f0 = max(0, frame - 1)
    f1 = min(S_power.shape[1], frame + 3)

    def band_rms(key: str) -> float:
        seg = band_strengths[key][f0:f1]
        return float(np.sqrt((seg**2).mean() + 1e-12))

    e_kick = band_rms("kick_sub")
    e_snare_b = band_rms("snare_body")
    e_snare_c = band_rms("snare_crack")
    e_hihat = band_rms("hihat_lo")
    e_cymbal = band_rms("cymbal")
    e_rim = band_rms("rim_band")
    e_tom_hi = band_rms("tom_hi_band")
    e_tom_mid = band_rms("tom_mid_band")
    e_tom_lo = band_rms("tom_lo_band")

    total = e_kick + e_snare_b + e_snare_c + e_hihat + e_cymbal + e_rim + e_tom_hi + e_tom_mid + e_tom_lo + 1e-12

    r_kick = e_kick / total
    r_snare_b = e_snare_b / total
    r_snare_c = e_snare_c / total
    r_hihat = e_hihat / total
    r_cymbal = e_cymbal / total
    r_rim = e_rim / total
    r_tom_hi = e_tom_hi / total
    r_tom_mid = e_tom_mid / total
    r_tom_lo = e_tom_lo / total

    detected: List[Tuple[str, float]] = []

    if r_kick >= THRESHOLDS["kick"]:
        detected.append(("kick", float(np.clip(r_kick / THRESHOLDS["kick"] - 0.5, 0.0, 1.0))))

    snare_score = r_snare_c * 1.5 + r_snare_b * 0.8
    if snare_score >= THRESHOLDS["snare"]:
        detected.append(("snare", float(np.clip(snare_score / THRESHOLDS["snare"] - 0.5, 0.0, 1.0))))

    if r_hihat >= THRESHOLDS["hihat"]:
        hihat_conf = float(np.clip(r_hihat / THRESHOLDS["hihat"] - 0.5, 0.0, 1.0))
        detected.append(("hihat_open" if _hihat_is_open(S_power, freqs, frame) else "hihat_closed", hihat_conf))

    if r_cymbal >= THRESHOLDS["cymbal"]:
        cymbal_conf = float(np.clip(r_cymbal / THRESHOLDS["cymbal"] - 0.5, 0.0, 1.0))
        hi_mask = freqs >= 10_000
        if hi_mask.any():
            centroid_num = (freqs[hi_mask] * S_power[hi_mask, frame]).sum()
            centroid_den = S_power[hi_mask, frame].sum() + 1e-12
            centroid = centroid_num / centroid_den
        else:
            centroid = 12_000.0
        detected.append(("crash" if centroid > 13_000 else "ride", cymbal_conf))

    if r_rim >= THRESHOLDS["rim"] and r_snare_c < 0.35:
        detected.append(("rim", float(np.clip(r_rim / THRESHOLDS["rim"] - 0.5, 0.0, 1.0))))

    snare_crack_suppression = r_snare_c > 0.22
    if not snare_crack_suppression:
        tom_hi_score = r_tom_hi - r_hihat * 0.25 - r_kick * 0.20
        if tom_hi_score >= THRESHOLDS["tom_hi"]:
            detected.append(("tom_hi", float(np.clip(tom_hi_score / THRESHOLDS["tom_hi"] - 0.5, 0.0, 1.0))))

        tom_mid_score = r_tom_mid - r_hihat * 0.20 - r_kick * 0.25
        if tom_mid_score >= THRESHOLDS["tom_mid"]:
            detected.append(("tom_mid", float(np.clip(tom_mid_score / THRESHOLDS["tom_mid"] - 0.5, 0.0, 1.0))))

        tom_lo_score = r_tom_lo - r_kick * 0.45 - r_hihat * 0.15
        if tom_lo_score >= THRESHOLDS["tom_lo"]:
            detected.append(("tom_lo", float(np.clip(tom_lo_score / THRESHOLDS["tom_lo"] - 0.5, 0.0, 1.0))))

    if not detected:
        best = max(
            [
                ("kick", r_kick),
                ("snare", r_snare_b + r_snare_c),
                ("hihat_closed", r_hihat),
                ("crash", r_cymbal),
                ("tom_hi", r_tom_hi),
            ],
            key=lambda item: item[1],
        )
        detected.append((best[0], 0.35))

    return detected


def transcribe(drum_stem_path: str, bpm: Optional[float] = None) -> List[DrumEvent]:
    del bpm
    logger.info("Loading drum stem: %s", drum_stem_path)
    y_raw, sr_orig = librosa.load(drum_stem_path, sr=None, mono=True)

    if sr_orig != SR:
        y_raw = librosa.resample(y_raw, orig_sr=sr_orig, target_sr=SR)

    rms = float(np.sqrt(np.mean(y_raw**2))) if y_raw.size else 0.0
    if rms > 1e-6:
        y_raw = y_raw / rms

    _, y = librosa.effects.hpss(y_raw, margin=(1, 3))

    D = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, window="hann", center=False)
    S_power = np.abs(D) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)

    band_strengths: Dict[str, np.ndarray] = {}
    band_onsets_frames: Dict[str, np.ndarray] = {}
    for band_name, (lo, hi) in FREQ_BANDS.items():
        energy = _band_energy(S_power, freqs, lo, hi)
        flux = np.maximum(0, np.diff(energy, prepend=energy[0]))
        band_strengths[band_name] = flux
        threshold = _adaptive_threshold(flux, window_frames=75, k=1.8)
        band_onsets_frames[band_name] = _peak_pick(flux, threshold)

    if not band_onsets_frames:
        return []

    non_empty = [frames for frames in band_onsets_frames.values() if len(frames) > 0]
    if not non_empty:
        logger.warning("No onsets detected in drum stem.")
        return []

    all_frames = np.unique(np.concatenate(non_empty))
    merged_frames: List[int] = []
    for frame in all_frames:
        if merged_frames and (frame - merged_frames[-1]) <= 2:
            continue
        merged_frames.append(int(frame))

    events: List[DrumEvent] = []
    for frame in merged_frames:
        detections = _classify_onset_multi(S_power, freqs, frame, band_strengths)
        time_sec = _frame_to_time(frame)

        for instrument, base_conf in detections:
            velocity_band = INSTRUMENT_VELOCITY_BAND[instrument]
            if frame < len(band_strengths[velocity_band]):
                inst_conf = _peak_confidence(band_strengths[velocity_band], frame)
            else:
                inst_conf = base_conf
            final_conf = float((base_conf + inst_conf) / 2.0)

            lo, hi = FREQ_BANDS[velocity_band]
            band_mask = (freqs >= lo) & (freqs <= hi)
            band_frame_energy = float(S_power[band_mask, frame].sum()) if band_mask.any() else float(S_power[:, frame].sum())
            velocity = _energy_to_velocity(float(10 * np.log10(band_frame_energy + 1e-10)))

            events.append(
                DrumEvent(
                    instrument=instrument,
                    time_sec=round(time_sec, 4),
                    velocity=velocity,
                    confidence=round(final_conf, 3),
                )
            )

    return _merge_duplicate_events(events)


def transcribe_drums(drum_audio_path: str) -> Tuple[List[DrumEvent], float]:
    bpm, _ = detect_bpm_and_beats(drum_audio_path)
    events = transcribe(drum_audio_path, bpm=bpm)
    return events, bpm
