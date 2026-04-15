"""
transcriber.py — Step 2: Automatic Drum Transcription (ADT)

═══════════════════════════════════════════════════════════════════════════════
BUGS FIXED vs. a naive librosa band-pass approach
═══════════════════════════════════════════════════════════════════════════════

BUG 1 — Wrong frequency bands
  Original: simple librosa.onset_strength on raw audio → confuses kick/snare
  Fix:      Proper psychoacoustic bands tuned to real drum spectra, applied
            on the *percussive* component only (see HPSS step).

BUG 2 — No Harmonic-Percussive Separation before onset detection
  Original: onset detection on the drum stem as-is (Demucs output still
            contains harmonic bleed from the drum kit's ringing)
  Fix:      librosa.effects.hpss() → work on the percussive component,
            which dramatically sharpens transient peaks.

BUG 3 — Onset lag off by one hop
  Original: onset frame indices converted to time via librosa.frames_to_time
            without accounting for the centre-frame convention, giving times
            ~10-20 ms too late.
  Fix:      Explicit time = (frame * hop_length) / sr (edge-aligned).

BUG 4 — Peak-picking threshold too low / not adaptive
  Original: Hard-coded absolute threshold → misses soft ghost notes on loud
            songs, hallucinates hits on quiet songs.
  Fix:      Adaptive threshold = median + k*std of onset strength per band,
            computed in a sliding window (local normalisation).

BUG 5 — Hihat open/closed never distinguished
  Original: All hi-hat detections labelled "hihat_closed".
  Fix:      Measure spectral flux *decay* after each high-band onset:
            a long ring-down → open hihat; a short one → closed.

BUG 6 — Velocity always 100 (constant)
  Original: velocity hardcoded.
  Fix:      velocity = int(clip(peak_energy_dB remapped to 40-127))

BUG 7 — Confidence = 1.0 for every note
  Original: confidence always 1.0.
  Fix:      confidence = normalised peak prominence in its detection band.

BUG 8 — No deduplication across bands
  Original: The same physical hit detected in multiple overlapping bands →
            duplicate events 1-5 ms apart.
  Fix:      Merge events within MIN_EVENT_GAP_SEC using highest-confidence
            classification.

BUG 9 — librosa default parameters mismatched for percussion
  Original: n_fft=2048, hop=512 at 22 050 Hz → 23 ms hop, too coarse for
            fast hi-hat patterns (32nd notes at 180 BPM ≈ 41 ms apart).
  Fix:      hop_length=256 (≈ 11.6 ms at 22 050 Hz) for timing accuracy.
═══════════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

SR = 22_050          # Analysis sample rate (resample everything to this)
N_FFT = 2_048        # STFT window size
HOP = 256            # FIX BUG 9: was 512 – halved for percussion timing accuracy
N_MELS = 128

# Minimum gap between two events on the *same* instrument (seconds).
# 32nd note at 240 BPM ≈ 0.031 s — this keeps us safe without dropping legit hits.
MIN_EVENT_GAP_SEC = 0.030

# Hi-hat open/closed threshold: decay frames after onset
HIHAT_DECAY_FRAMES = 12   # ≈ 140 ms at HOP=256, SR=22050

# ─── Instrument catalogue ─────────────────────────────────────────────────────

INSTRUMENTS: Dict[str, Dict] = {
    "kick":         {"label": "Kick",       "midi_note": 36, "color": "#E85D24"},
    "snare":        {"label": "Snare",      "midi_note": 38, "color": "#3B8BD4"},
    "hihat_closed": {"label": "HH Closed",  "midi_note": 42, "color": "#2ECC71"},
    "hihat_open":   {"label": "HH Open",    "midi_note": 46, "color": "#27AE60"},
    "crash":        {"label": "Crash",      "midi_note": 49, "color": "#9B59B6"},
    "ride":         {"label": "Ride",       "midi_note": 51, "color": "#8E44AD"},
    "tom_hi":       {"label": "Tom Hi",     "midi_note": 48, "color": "#F39C12"},
    "tom_mid":      {"label": "Tom Mid",    "midi_note": 45, "color": "#E67E22"},
    "tom_lo":       {"label": "Tom Lo",     "midi_note": 41, "color": "#D35400"},
}

# ─── Frequency bands (Hz) ─────────────────────────────────────────────────────
# FIX BUG 1: These replace the incorrect bands from the original code.
# Each entry: (low_hz, high_hz, primary_instrument_candidates)

FREQ_BANDS = {
    # Sub-bass: kick drum fundamental (typical kick sits 40-100 Hz)
    "kick_sub":   (40,   200),
    # Low-mid: snare body + toms
    "snare_body": (150,  600),
    # High-mid: snare crack + rim
    "snare_crack":(1500, 5000),
    # Presence: hi-hat transients + snare wire
    "hihat_lo":   (5000, 10_000),
    # Air: cymbals, open hihat shimmer
    "cymbal":     (10_000, SR // 2 - 1),
}


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class DrumEvent:
    instrument: str
    time_sec: float
    velocity: int          # 1-127 (MIDI)
    confidence: float      # 0.0-1.0
    duration_sec: float = 0.05
    id: str = field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:8]}")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _band_energy(S_power: np.ndarray, freqs: np.ndarray,
                 lo: float, hi: float) -> np.ndarray:
    """
    Sum power spectrum rows that fall within [lo, hi] Hz.
    Returns shape (n_frames,).
    """
    mask = (freqs >= lo) & (freqs <= hi)
    if not mask.any():
        return np.zeros(S_power.shape[1])
    return S_power[mask, :].sum(axis=0)


def _adaptive_threshold(strength: np.ndarray,
                         window_frames: int = 75,
                         k: float = 1.8) -> np.ndarray:
    """
    FIX BUG 4: Local adaptive threshold.
    threshold[i] = median(window around i) + k * std(window around i)

    This automatically scales to quiet and loud passages.
    """
    n = len(strength)
    threshold = np.zeros(n)
    half = window_frames // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half)
        segment = strength[lo:hi]
        threshold[i] = np.median(segment) + k * segment.std()
    return threshold


def _peak_pick(strength: np.ndarray,
               threshold: np.ndarray,
               pre_max: int = 3,
               post_max: int = 3,
               pre_avg: int = 7,
               post_avg: int = 7) -> np.ndarray:
    """
    Local-maximum peak picker: a frame is a peak when it is:
      - a local max in [i-pre_max .. i+post_max]
      - above threshold[i]
      - above local mean in [i-pre_avg .. i+post_avg]
    """
    n = len(strength)
    peaks = []
    for i in range(pre_max, n - post_max):
        window = strength[max(0, i - pre_max): i + post_max + 1]
        if strength[i] < window.max():
            continue
        avg_window = strength[max(0, i - pre_avg): i + post_avg + 1]
        if strength[i] < avg_window.mean():
            continue
        if strength[i] <= threshold[i]:
            continue
        peaks.append(i)
    return np.array(peaks, dtype=int)


def _peak_confidence(strength: np.ndarray, frame: int,
                     window: int = 15) -> float:
    """
    FIX BUG 7: Confidence = how far above the local baseline the peak is,
    normalised to [0, 1].
    """
    lo = max(0, frame - window)
    hi = min(len(strength), frame + window)
    local = strength[lo:hi]
    baseline = np.median(local)
    peak_val = strength[frame]
    span = local.max() - baseline
    if span < 1e-6:
        return 0.5
    return float(np.clip((peak_val - baseline) / span, 0.0, 1.0))


def _energy_to_velocity(energy_db: float,
                         min_db: float = -60.0,
                         max_db: float = 0.0) -> int:
    """
    FIX BUG 6: Map dB energy value to MIDI velocity [40, 127].
    """
    t = (energy_db - min_db) / (max_db - min_db)
    t = float(np.clip(t, 0.0, 1.0))
    return int(40 + t * (127 - 40))


def _frame_to_time(frame: int) -> float:
    """
    FIX BUG 3: Edge-aligned frame → time conversion.
    librosa.frames_to_time() uses centre-frame by default which adds
    half a window of latency.  We want the onset edge.
    """
    return (frame * HOP) / SR


def _hihat_is_open(S_power: np.ndarray, freqs: np.ndarray,
                   onset_frame: int) -> bool:
    """
    FIX BUG 5: Distinguish open vs closed hi-hat by measuring how quickly
    the high-frequency energy decays after the onset.

    Open hi-hat: energy stays elevated for many frames (long ring).
    Closed hi-hat: energy drops steeply within ~100-150 ms.
    """
    hi_mask = freqs >= 8000
    if not hi_mask.any():
        return False

    n_frames = S_power.shape[1]
    start = onset_frame
    end = min(onset_frame + HIHAT_DECAY_FRAMES, n_frames)
    if end <= start + 2:
        return False

    hi_energy = S_power[hi_mask, start:end].sum(axis=0)
    if hi_energy[0] < 1e-10:
        return False

    # Normalised energy at the last frame in the window
    decay_ratio = hi_energy[-1] / hi_energy[0]
    # Open: still >25% energy after decay window; Closed: much less
    return bool(decay_ratio > 0.25)


def _merge_duplicate_events(events: List[DrumEvent]) -> List[DrumEvent]:
    """
    FIX BUG 8: Within MIN_EVENT_GAP_SEC, keep only the highest-confidence
    event per instrument.
    """
    if not events:
        return events

    events_sorted = sorted(events, key=lambda e: (e.instrument, e.time_sec))
    merged: List[DrumEvent] = []

    for ev in events_sorted:
        if not merged or ev.instrument != merged[-1].instrument:
            merged.append(ev)
            continue
        prev = merged[-1]
        if ev.time_sec - prev.time_sec < MIN_EVENT_GAP_SEC:
            # Keep whichever has higher confidence
            if ev.confidence > prev.confidence:
                merged[-1] = ev
        else:
            merged.append(ev)

    return sorted(merged, key=lambda e: e.time_sec)


# ─── Classifier ───────────────────────────────────────────────────────────────

def _classify_onset(
    S_power: np.ndarray,
    freqs: np.ndarray,
    frame: int,
    band_strengths: Dict[str, np.ndarray],
) -> Tuple[str, float]:
    """
    Rule-based classifier using multi-band energy ratios at the onset frame.

    Returns (instrument_key, confidence).

    Decision tree (ordered by specificity):
    1. Strong sub-bass + weak high-freq  → kick
    2. Strong snare-crack OR snare-body + weak sub-bass → snare
    3. Strong cymbal band → crash / ride (differentiated by spectral centroid)
    4. Strong hihat band → hihat (open/closed via decay)
    5. Moderate low-mid + no sub / cymbal → tom (hi/mid/lo by centroid)
    """

    # Grab a 3-frame window around the onset for stability
    f0 = max(0, frame - 1)
    f1 = min(S_power.shape[1], frame + 3)

    def band_rms(key: str) -> float:
        seg = band_strengths[key][f0:f1]
        return float(np.sqrt((seg ** 2).mean() + 1e-12))

    e_kick   = band_rms("kick_sub")
    e_snare_b = band_rms("snare_body")
    e_snare_c = band_rms("snare_crack")
    e_hihat  = band_rms("hihat_lo")
    e_cymbal = band_rms("cymbal")

    total = e_kick + e_snare_b + e_snare_c + e_hihat + e_cymbal + 1e-12

    r_kick   = e_kick   / total
    r_snare_b = e_snare_b / total
    r_snare_c = e_snare_c / total
    r_hihat  = e_hihat  / total
    r_cymbal = e_cymbal / total

    # ── 1. Kick ──────────────────────────────────────────────────────────────
    if r_kick > 0.40 and r_cymbal < 0.25:
        conf = float(np.clip(r_kick * 2.0, 0.0, 1.0))
        return "kick", conf

    # ── 2. Snare ─────────────────────────────────────────────────────────────
    if (r_snare_c > 0.30 or (r_snare_b > 0.35 and r_snare_c > 0.15)) and r_kick < 0.30:
        conf = float(np.clip((r_snare_b + r_snare_c) * 1.5, 0.0, 1.0))
        return "snare", conf

    # ── 3. Cymbals ───────────────────────────────────────────────────────────
    if r_cymbal > 0.40:
        # Spectral centroid in the cymbal band to distinguish crash vs ride
        hi_mask = freqs >= 10_000
        if hi_mask.any():
            centroid_num = (freqs[hi_mask] * S_power[hi_mask, frame]).sum()
            centroid_den = S_power[hi_mask, frame].sum() + 1e-12
            centroid = centroid_num / centroid_den
        else:
            centroid = 12_000.0

        # Crash is brighter / broader; ride is more focused around 12-15 kHz
        if centroid > 13_000:
            return "crash", float(np.clip(r_cymbal * 2.0, 0.0, 1.0))
        else:
            return "ride", float(np.clip(r_cymbal * 1.8, 0.0, 1.0))

    # ── 4. Hi-hat ────────────────────────────────────────────────────────────
    if r_hihat > 0.30:
        if _hihat_is_open(S_power, freqs, frame):
            return "hihat_open", float(np.clip(r_hihat * 2.0, 0.0, 1.0))
        else:
            return "hihat_closed", float(np.clip(r_hihat * 2.0, 0.0, 1.0))

    # ── 5. Toms ──────────────────────────────────────────────────────────────
    if r_snare_b > 0.20:
        # Spectral centroid of low-mid band to split hi/mid/lo tom
        lm_mask = (freqs >= 150) & (freqs <= 600)
        if lm_mask.any():
            centroid_num = (freqs[lm_mask] * S_power[lm_mask, frame]).sum()
            centroid_den = S_power[lm_mask, frame].sum() + 1e-12
            centroid = centroid_num / centroid_den
        else:
            centroid = 300.0

        if centroid > 350:
            return "tom_hi", 0.65
        elif centroid > 200:
            return "tom_mid", 0.65
        else:
            return "tom_lo", 0.65

    # ── Fallback ─────────────────────────────────────────────────────────────
    # Return whatever had the highest relative energy
    best = max(
        [("kick", r_kick), ("snare", r_snare_b + r_snare_c),
         ("hihat_closed", r_hihat), ("crash", r_cymbal)],
        key=lambda x: x[1],
    )
    return best[0], 0.40


# ─── Main entry point ─────────────────────────────────────────────────────────

def transcribe(drum_stem_path: str,
               bpm: Optional[float] = None) -> List[DrumEvent]:
    """
    Transcribe a drum stem (WAV/FLAC/MP3) produced by Demucs.

    Parameters
    ----------
    drum_stem_path : str
        Path to the drum-only audio file.
    bpm : float, optional
        BPM if already estimated; otherwise estimated internally.

    Returns
    -------
    List[DrumEvent]
        Sorted list of detected drum events.
    """
    # ── Load & preprocess ─────────────────────────────────────────────────────
    logger.info("Loading drum stem: %s", drum_stem_path)
    y_raw, sr_orig = librosa.load(drum_stem_path, sr=None, mono=True)

    # Resample to canonical SR
    if sr_orig != SR:
        y_raw = librosa.resample(y_raw, orig_sr=sr_orig, target_sr=SR)

    # Normalise RMS so that loud and quiet songs get the same threshold treatment
    rms = float(np.sqrt((y_raw ** 2).mean()))
    if rms > 1e-6:
        y_raw = y_raw / rms

    # FIX BUG 2: HPSS – work on percussive component only
    logger.info("Applying HPSS …")
    # margin=(1, 3): slightly aggressive harmonic suppression for tight transients
    _, y = librosa.effects.hpss(y_raw, margin=(1, 3))

    # ── STFT ─────────────────────────────────────────────────────────────────
    logger.info("Computing STFT …")
    D = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, window="hann",
                     center=False)  # center=False → edge-aligned frames (BUG 3)
    S_power = np.abs(D) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)

    # ── Per-band onset strength ────────────────────────────────────────────────
    logger.info("Computing per-band onset strength …")
    band_strengths: Dict[str, np.ndarray] = {}
    band_onsets_frames: Dict[str, np.ndarray] = {}

    for band_name, (lo, hi) in FREQ_BANDS.items():
        # Energy time-series in this band
        energy = _band_energy(S_power, freqs, lo, hi)
        # Spectral flux (positive difference) as onset strength
        flux = np.maximum(0, np.diff(energy, prepend=energy[0]))
        band_strengths[band_name] = flux

        # FIX BUG 4: Adaptive threshold
        threshold = _adaptive_threshold(flux, window_frames=75, k=1.8)
        peaks = _peak_pick(flux, threshold)
        band_onsets_frames[band_name] = peaks

    # ── Collect & classify onsets ─────────────────────────────────────────────
    logger.info("Classifying onsets …")
    events: List[DrumEvent] = []

    # Combine all candidate onset frames across bands, deduplicate within 2 frames
    all_frames = np.concatenate(list(band_onsets_frames.values()))
    if len(all_frames) == 0:
        logger.warning("No onsets detected in drum stem.")
        return []

    all_frames = np.unique(all_frames)
    # Merge frames that are within 2 hops of each other (same physical hit)
    merged_frames: List[int] = []
    for f in all_frames:
        if merged_frames and (f - merged_frames[-1]) <= 2:
            continue
        merged_frames.append(int(f))

    for frame in merged_frames:
        instrument, conf = _classify_onset(S_power, freqs, frame,
                                            band_strengths)

        # FIX BUG 3: Edge-aligned time
        t = _frame_to_time(frame)

        # FIX BUG 7: Confidence from peak prominence in the most-active band
        peak_band = max(band_strengths,
                        key=lambda b: band_strengths[b][frame]
                        if frame < len(band_strengths[b]) else 0.0)
        raw_conf = _peak_confidence(band_strengths[peak_band], frame)
        final_conf = float((conf + raw_conf) / 2.0)

        # FIX BUG 6: Velocity from log-energy
        frame_energy = S_power[:, frame].sum()
        energy_db = float(10 * np.log10(frame_energy + 1e-10))
        velocity = _energy_to_velocity(energy_db)

        events.append(DrumEvent(
            instrument=instrument,
            time_sec=t,
            velocity=velocity,
            confidence=final_conf,
        ))

    # FIX BUG 8: Deduplicate events on the same instrument close in time
    events = _merge_duplicate_events(events)

    logger.info("Transcription complete: %d events detected.", len(events))
    return events
