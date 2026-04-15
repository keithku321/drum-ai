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

# ── Multi-label detection thresholds ─────────────────────────────────────────
# Each instrument is evaluated *independently* against its own threshold.
# Lower  → more sensitive (more hits, more false positives).
# Higher → more precise   (fewer hits, more false negatives).
# These are the primary knobs to tune if recognition is over/under-detecting.
THRESHOLDS: Dict[str, float] = {
    "kick":    0.30,   # sub-bass ratio needed to fire a kick
    "snare":   0.22,   # weighted snare score (crack × 1.5 + body × 0.8)
    "rim":     0.20,   # rim_band ratio; suppressed when snare_crack is low
    "hihat":   0.25,   # hihat_lo ratio (shared for open and closed)
    "cymbal":  0.30,   # cymbal band ratio (shared for crash and ride)
    # Per-tom thresholds — each evaluated independently using its own band.
    # tom_lo is slightly lower because floor-tom energy overlaps kick_sub
    # and the residual after kick subtraction is naturally smaller.
    "tom_hi":  0.16,
    "tom_mid": 0.16,
    "tom_lo":  0.13,
}

# Which frequency band drives the *velocity* estimate for each instrument.
# Each tom now points to its own dedicated band for independent velocity tracking.
INSTRUMENT_VELOCITY_BAND: Dict[str, str] = {
    "kick":         "kick_sub",
    "snare":        "snare_body",
    "rim":          "rim_band",
    "hihat_closed": "hihat_lo",
    "hihat_open":   "hihat_lo",
    "crash":        "cymbal",
    "ride":         "cymbal",
    "tom_hi":       "tom_hi_band",   # was "snare_body" — now independent
    "tom_mid":      "tom_mid_band",  # was "snare_body" — now independent
    "tom_lo":       "tom_lo_band",   # was "snare_body" — now independent
}

# ─── Instrument catalogue ─────────────────────────────────────────────────────

INSTRUMENTS: Dict[str, Dict] = {
    # ── Core kit ──────────────────────────────────────────────────────────────
    "kick":         {"label": "Kick",        "midi_note": 36, "color": "#E85D24"},
    "snare":        {"label": "Snare",       "midi_note": 38, "color": "#3B8BD4"},
    "rim":          {"label": "Rim / X-Stk", "midi_note": 37, "color": "#5DADE2"},
    # ── Hi-hats ───────────────────────────────────────────────────────────────
    "hihat_closed": {"label": "HH Closed",   "midi_note": 42, "color": "#2ECC71"},
    "hihat_open":   {"label": "HH Open",     "midi_note": 46, "color": "#27AE60"},
    # ── Cymbals ───────────────────────────────────────────────────────────────
    "crash":        {"label": "Crash",       "midi_note": 49, "color": "#9B59B6"},
    "ride":         {"label": "Ride",        "midi_note": 51, "color": "#8E44AD"},
    # ── Toms (GM MIDI notes: Hi=48, Mid=45, Lo/Floor=41) ─────────────────────
    # Each tom has its own frequency band, onset detection, and velocity track.
    # Fundamental ranges: tom_hi ≈ 200-300 Hz, tom_mid ≈ 120-200 Hz,
    #                     tom_lo ≈ 70-120 Hz (floor tom, nearest to kick)
    "tom_hi":       {"label": "Tom Hi",      "midi_note": 48, "color": "#F39C12"},
    "tom_mid":      {"label": "Tom Mid",     "midi_note": 45, "color": "#E67E22"},
    "tom_lo":       {"label": "Tom Lo",      "midi_note": 41, "color": "#D35400"},
}

# ─── Frequency bands (Hz) ─────────────────────────────────────────────────────
# Every band in this dict participates in onset detection independently.
# Adding tom-specific bands means fills generate their own onset candidates
# even when snare_body is quiet — previously the biggest detection gap.
#
# Tom fundamental ranges (vary by drum size/tuning, these are typical):
#   tom_hi  (8"-10" rack tom) : fundamental 220-320 Hz, body up to 700 Hz
#   tom_mid (12"-13" tom)     : fundamental 130-220 Hz, body up to 450 Hz
#   tom_lo  (16" floor tom)   : fundamental 70-130 Hz,  body up to 250 Hz
#
# The snare_crack band (1.5-5 kHz) is the primary snare-vs-tom discriminator:
# snares have strong crack energy from the wire; toms do not.

FREQ_BANDS = {
    # ── Low end ───────────────────────────────────────────────────────────────
    "kick_sub":     (40,    200),   # Kick fundamental + sub-bass punch
    "tom_lo_band":  (55,    200),   # Floor tom — overlaps kick_sub intentionally;
                                    # distinguished by spectral shape in classifier
    "tom_mid_band": (100,   400),   # Mid tom body
    # ── Mid ───────────────────────────────────────────────────────────────────
    "snare_body":   (150,   600),   # Snare body (shared with tom_hi; crack gate
                                    # separates them in the classifier)
    "tom_hi_band":  (200,   700),   # High tom body
    "rim_band":     (700,  2500),   # Rim shot / cross-stick click peak
    # ── High ──────────────────────────────────────────────────────────────────
    "snare_crack":  (1500, 5000),   # Snare wire rattle — KEY tom discriminator
    "hihat_lo":     (5000, 10_000), # Hi-hat transients
    "cymbal":       (10_000, SR // 2 - 1),  # Cymbals (crash / ride)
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


# ─── Multi-label Classifier ───────────────────────────────────────────────────

def _classify_onset_multi(
    S_power: np.ndarray,
    freqs: np.ndarray,
    frame: int,
    band_strengths: Dict[str, np.ndarray],
) -> List[Tuple[str, float]]:
    """
    Multi-label classifier: returns ALL instruments that fired at this onset.

    Each instrument is evaluated independently against its own threshold —
    there is no mutual exclusion.  A single physical onset can (and often
    does) produce hits on more than one instrument, e.g.:

        beat 1  →  kick + hihat_closed
        drop    →  kick + snare + crash
        fill    →  snare + tom_hi

    Returns
    -------
    List of (instrument_key, base_confidence) tuples, one per instrument
    that crossed its threshold.  The list is never empty: if nothing fires,
    the highest-energy candidate is returned at low confidence (0.35).
    """
    # 3-frame window around the onset for spectral stability
    f0 = max(0, frame - 1)
    f1 = min(S_power.shape[1], frame + 3)

    def band_rms(key: str) -> float:
        seg = band_strengths[key][f0:f1]
        return float(np.sqrt((seg ** 2).mean() + 1e-12))

    e_kick    = band_rms("kick_sub")
    e_snare_b = band_rms("snare_body")
    e_snare_c = band_rms("snare_crack")
    e_hihat   = band_rms("hihat_lo")
    e_cymbal  = band_rms("cymbal")

    total = e_kick + e_snare_b + e_snare_c + e_hihat + e_cymbal + 1e-12

    r_kick    = e_kick    / total
    r_snare_b = e_snare_b / total
    r_snare_c = e_snare_c / total
    r_hihat   = e_hihat   / total
    r_cymbal  = e_cymbal  / total

    detected: List[Tuple[str, float]] = []

    # ── Kick ─────────────────────────────────────────────────────────────────
    # Fires whenever sub-bass dominates, regardless of co-occurring instruments.
    if r_kick >= THRESHOLDS["kick"]:
        conf = float(np.clip(r_kick / THRESHOLDS["kick"] - 0.5, 0.0, 1.0))
        detected.append(("kick", conf))

    # ── Snare ─────────────────────────────────────────────────────────────────
    # Crack evidence is weighted more heavily than body (more discriminative).
    # Does NOT suppress when kick is present — kick+snare is a common hit.
    snare_score = r_snare_c * 1.5 + r_snare_b * 0.8
    if snare_score >= THRESHOLDS["snare"]:
        conf = float(np.clip(snare_score / THRESHOLDS["snare"] - 0.5, 0.0, 1.0))
        detected.append(("snare", conf))

    # ── Hi-hat (open / closed) ────────────────────────────────────────────────
    # Open and closed are mutually exclusive with *each other* but not with
    # kick or snare.  The open/closed decision is made via spectral decay.
    if r_hihat >= THRESHOLDS["hihat"]:
        conf = float(np.clip(r_hihat / THRESHOLDS["hihat"] - 0.5, 0.0, 1.0))
        if _hihat_is_open(S_power, freqs, frame):
            detected.append(("hihat_open", conf))
        else:
            detected.append(("hihat_closed", conf))

    # ── Cymbals (crash / ride) ────────────────────────────────────────────────
    # Distinguished by spectral centroid: crash is broader/brighter; ride is
    # more focused.  Both can co-occur with kick or snare (e.g. crash on drop).
    if r_cymbal >= THRESHOLDS["cymbal"]:
        conf = float(np.clip(r_cymbal / THRESHOLDS["cymbal"] - 0.5, 0.0, 1.0))
        hi_mask = freqs >= 10_000
        if hi_mask.any():
            centroid_num = (freqs[hi_mask] * S_power[hi_mask, frame]).sum()
            centroid_den = S_power[hi_mask, frame].sum() + 1e-12
            centroid     = centroid_num / centroid_den
        else:
            centroid = 12_000.0
        detected.append(("crash" if centroid > 13_000 else "ride", conf))

    # ── Rim shot / Cross-stick ────────────────────────────────────────────────
    # Rim shots have a sharp click centred in the 700-2500 Hz range with much
    # less snare-wire rattle than a full snare hit.  They are common as ghost
    # notes and in ballad patterns.
    e_rim = band_rms("rim_band")
    r_rim = e_rim / total
    # Rim fires when mid-high click is present but crack is NOT dominant
    # (distinguishes rim from a hard snare which also has strong rim_band energy)
    if r_rim >= THRESHOLDS["rim"] and r_snare_c < 0.35:
        conf = float(np.clip(r_rim / THRESHOLDS["rim"] - 0.5, 0.0, 1.0))
        detected.append(("rim", conf))

    # ── Toms ─────────────────────────────────────────────────────────────────
    # Each tom is detected independently using its own dedicated frequency band.
    # This gives three separate onset-detection streams, so a fill (tom_hi →
    # tom_mid → tom_lo) generates candidates in each respective band rather
    # than competing for detections in the shared snare_body band.
    #
    # Primary snare-vs-tom gate:
    #   HIGH snare_crack energy  → this is a snare, not a tom.
    #   Toms have almost no energy above ~1 kHz relative to their body.
    #
    # Primary kick-vs-tom_lo gate:
    #   We allow kick + tom_lo to co-fire (some players hit floor tom and
    #   kick together), but penalise tom_lo score when kick_sub is very
    #   dominant so a lone kick doesn't hallucinate a floor tom.

    # Snare crack gate — shared by all three toms
    snare_crack_suppression = r_snare_c > 0.22

    # ── Tom Hi ────────────────────────────────────────────────────────────────
    if not snare_crack_suppression:
        e_tom_hi = band_rms("tom_hi_band")
        r_tom_hi = e_tom_hi / total
        # Penalise when hihat is co-active (hihat has energy in tom_hi_band too)
        tom_hi_score = r_tom_hi - r_hihat * 0.25 - r_kick * 0.20
        if tom_hi_score >= THRESHOLDS["tom_hi"]:
            conf = float(np.clip(tom_hi_score / THRESHOLDS["tom_hi"] - 0.5, 0.0, 1.0))
            detected.append(("tom_hi", conf))

    # ── Tom Mid ───────────────────────────────────────────────────────────────
    if not snare_crack_suppression:
        e_tom_mid = band_rms("tom_mid_band")
        r_tom_mid = e_tom_mid / total
        tom_mid_score = r_tom_mid - r_hihat * 0.20 - r_kick * 0.25
        if tom_mid_score >= THRESHOLDS["tom_mid"]:
            conf = float(np.clip(tom_mid_score / THRESHOLDS["tom_mid"] - 0.5, 0.0, 1.0))
            detected.append(("tom_mid", conf))

    # ── Tom Lo (Floor Tom) ────────────────────────────────────────────────────
    # Floor tom fundamentals sit inside kick_sub (55-180 Hz), so the penalty
    # for kick is stronger here, but we only suppress when kick is *very*
    # dominant (>0.55) to allow kick+floor-tom combos to still register both.
    if not snare_crack_suppression:
        e_tom_lo = band_rms("tom_lo_band")
        r_tom_lo = e_tom_lo / total
        tom_lo_score = r_tom_lo - r_kick * 0.45 - r_hihat * 0.15
        if tom_lo_score >= THRESHOLDS["tom_lo"]:
            conf = float(np.clip(tom_lo_score / THRESHOLDS["tom_lo"] - 0.5, 0.0, 1.0))
            detected.append(("tom_lo", conf))

    # ── Fallback ──────────────────────────────────────────────────────────────
    # If no instrument cleared its threshold (very quiet or unusual spectrum),
    # return the single strongest candidate at low confidence so the onset is
    # never silently dropped.
    if not detected:
        best = max(
            [("kick", r_kick), ("snare", r_snare_b + r_snare_c),
             ("hihat_closed", r_hihat), ("crash", r_cymbal),
             ("tom_hi", band_rms("tom_hi_band") / total)],
            key=lambda x: x[1],
        )
        detected.append((best[0], 0.35))

    return detected


# ─── Main entry point ─────────────────────────────────────────────────────────

def transcribe(drum_stem_path: str,
               bpm: Optional[float] = None) -> List[DrumEvent]:
    """
    Transcribe a drum stem WAV produced by Demucs.

    Each physical onset can produce multiple DrumEvents (one per instrument).
    Common simultaneous combinations: kick+hihat, kick+snare+crash, snare+tom.

    Parameters
    ----------
    drum_stem_path : str
        Path to the drum-only WAV file (float32, any sample rate).
    bpm : float, optional
        BPM if already estimated; otherwise estimated internally.

    Returns
    -------
    List[DrumEvent]
        Sorted list of detected drum events.  Multiple events may share
        the same time_sec when more than one instrument fired together.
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
        # Multi-label: one onset → potentially many instruments
        detections = _classify_onset_multi(S_power, freqs, frame, band_strengths)

        # Edge-aligned time (FIX BUG 3)
        t = _frame_to_time(frame)

        for instrument, base_conf in detections:
            # ── Per-instrument confidence ─────────────────────────────────────
            # Use the instrument's *own* primary band for peak prominence,
            # not the loudest band overall. This means a soft hihat alongside
            # a loud kick gets the hihat's true confidence, not the kick's.
            vel_band = INSTRUMENT_VELOCITY_BAND[instrument]
            if frame < len(band_strengths[vel_band]):
                inst_conf = _peak_confidence(band_strengths[vel_band], frame)
            else:
                inst_conf = base_conf
            final_conf = float((base_conf + inst_conf) / 2.0)

            # ── Per-instrument velocity ───────────────────────────────────────
            # Sum power only in the instrument's primary frequency band so that
            # a loud crash doesn't inflate the kick's velocity (and vice versa).
            lo, hi = FREQ_BANDS[vel_band]
            band_mask = (freqs >= lo) & (freqs <= hi)
            if band_mask.any():
                band_frame_energy = float(S_power[band_mask, frame].sum())
            else:
                band_frame_energy = float(S_power[:, frame].sum())
            energy_db = float(10 * np.log10(band_frame_energy + 1e-10))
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
