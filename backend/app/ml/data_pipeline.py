"""
data_pipeline.py — Mel Spectrogram extraction + DrumDataset for CRNN training

Pipeline overview
─────────────────
  Audio WAV (drum stem)
       │
       ▼
  compute_mel()          — librosa mel spectrogram → log-scale → normalise
       │
       ▼
  annotations_to_frames()— DrumScore JSON onset events → per-frame binary labels
                           with Gaussian smoothing around each onset
       │
       ▼
  DrumDataset            — slides a T-frame window across (spec, labels)
       │                   yielding (window_tensor, label_tensor) pairs
       ▼
  DataLoader             — batched, shuffled, ready for CRNN training

Annotation formats accepted
────────────────────────────
  1. DrumScore JSON  {"events": [{"instrument": "kick", "time_sec": 0.0}, …]}
  2. Bare list       [{"instrument": "snare", "time_sec": 0.25}, …]
  3. ENST-Drums .txt  "0.250\tkick\n0.500\tsnare\n…"

Window strategy
───────────────
  During training:  stride = 1 frame (full overlap) — every onset gets seen
                    as the centre of many windows.
  During inference: stride = SEQ_LEN // 2 — predictions are averaged over the
                    two overlapping windows covering each frame (see infer.py).

Label smoothing
───────────────
  A drum onset is not a perfect impulse — the attack spans 5-20 ms.
  We apply a Gaussian kernel (σ = 1 frame ≈ 23 ms) centred on each onset
  frame so the model learns a smooth activation curve rather than a hard
  spike.  The kernel is clipped at 1.0, so overlapping onsets don't exceed
  the valid [0, 1] range.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

try:
    import librosa
except ImportError:
    librosa = None

logger = logging.getLogger(__name__)

# ─── Configuration ────────────────────────────────────────────────────────────

@dataclass
class MelConfig:
    """
    All spectrogram parameters in one place.
    Matches the existing rule-based pipeline's sample rate and FFT size.
    hop_length=512 gives ≈23 ms per frame — standard for drum ADT.
    """
    sr:          int   = 22_050
    n_fft:       int   = 2_048
    hop_length:  int   = 512      # 23 ms / frame at 22050 Hz
    n_mels:      int   = 84       # 20 Hz – 11 kHz, good drum coverage
    fmin:        float = 20.0
    fmax:        float = 11_000.0
    top_db:      float = 80.0     # dynamic range for log compression
    seq_len:     int   = 25       # frames per training window (≈575 ms)
    stride:      int   = 1        # frame stride during dataset iteration
    label_sigma: float = 1.0      # Gaussian smoothing σ in frames

    @property
    def frame_duration_ms(self) -> float:
        return self.hop_length / self.sr * 1000.0

    @property
    def frames_per_sec(self) -> float:
        return self.sr / self.hop_length


# Default instrument set (multi-label targets).
# Extend this list to add more instruments — the model head resizes automatically.
DEFAULT_INSTRUMENTS = ["kick", "snare", "hihat_closed", "hihat_open"]
SUPPORTED_AUDIO_EXTENSIONS = [".wav", ".mp3", ".flac", ".ogg", ".m4a"]

# ─── Spectrogram computation ──────────────────────────────────────────────────

def compute_mel(audio_path: str,
                cfg: MelConfig = MelConfig()) -> np.ndarray:
    """
    Load a drum-stem WAV and return a normalised log-mel spectrogram.

    Returns
    -------
    np.ndarray, shape (n_mels, n_frames), dtype float32
        Values in [0, 1] — zero-mean, unit-variance normalisation applied
        globally so that quiet and loud songs have the same input scale.

    Steps
    -----
    1. Load mono at canonical SR (resamples if needed)
    2. librosa mel spectrogram
    3. Power → dB  (log compression)
    4. Clip to top_db dynamic range
    5. Global Z-score normalisation
    """
    if librosa is None:
        raise ImportError("librosa is required for audio feature extraction")

    y, sr_file = librosa.load(audio_path, sr=None, mono=True)
    if sr_file != cfg.sr:
        y = librosa.resample(y, orig_sr=sr_file, target_sr=cfg.sr)

    # Mel power spectrogram
    S = librosa.feature.melspectrogram(
        y=y,
        sr=cfg.sr,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        power=2.0,
    )

    # Log compression (dB scale, clipped dynamic range)
    S_db = librosa.power_to_db(S, ref=np.max, top_db=cfg.top_db)

    # Normalise to [μ=0, σ=1] globally across the spectrogram
    mu  = S_db.mean()
    std = S_db.std() + 1e-8
    S_norm = ((S_db - mu) / std).astype(np.float32)

    return S_norm   # shape: (n_mels, n_frames)


# ─── Annotation loading ───────────────────────────────────────────────────────

def _load_raw_events(annotation_path: str) -> List[Dict]:
    """
    Load onset annotations from DrumScore JSON, bare JSON list, or ENST .txt.
    Returns a list of {"instrument": str, "time_sec": float} dicts.
    """
    p = Path(annotation_path)

    # ── ENST-Drums .txt format ──
    if p.suffix == ".txt":
        events = []
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    t = float(parts[0])
                    inst = parts[1].lower()
                    events.append({"instrument": inst, "time_sec": t})
                except ValueError:
                    pass
        return events

    # ── JSON (DrumScore or bare list) ──
    raw = json.loads(p.read_text())
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and "events" in raw:
        return raw["events"]

    raise ValueError(
        f"Unsupported annotation format: {annotation_path}\n"
        "Expected DrumScore JSON, bare list, or ENST .txt"
    )


def _gaussian_kernel(sigma: float, radius: int) -> np.ndarray:
    """1-D Gaussian kernel, normalised so peak = 1.0 (not sum = 1)."""
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.max()


def annotations_to_frames(annotation_path: str,
                           n_frames: int,
                           cfg: MelConfig,
                           instruments: List[str]) -> np.ndarray:
    """
    Convert onset annotations to a per-frame multi-label matrix.

    Parameters
    ----------
    annotation_path : str
        Path to annotation file (DrumScore JSON or ENST .txt).
    n_frames : int
        Total number of spectrogram frames (must match compute_mel output).
    cfg : MelConfig
        Spectrogram config (for frame timing).
    instruments : list of str
        Ordered instrument list — defines the column order of the output.

    Returns
    -------
    np.ndarray, shape (n_frames, n_instruments), dtype float32
        Values in [0, 1].  Each onset is represented as a Gaussian bump
        centred on the nearest frame.  Multiple onsets can overlap.
    """
    events = _load_raw_events(annotation_path)
    n_inst = len(instruments)
    labels = np.zeros((n_frames, n_inst), dtype=np.float32)

    # Gaussian kernel: σ = label_sigma frames, radius = 3σ
    sigma  = cfg.label_sigma
    radius = int(np.ceil(3 * sigma))
    kernel = _gaussian_kernel(sigma, radius)

    inst_index = {name: i for i, name in enumerate(instruments)}

    for ev in events:
        inst = ev.get("instrument", "")
        # Normalise common annotation variants (ENST uses "bd", "sd", "hhc"…)
        inst = _normalise_instrument_name(inst)
        if inst not in inst_index:
            continue

        t_sec  = float(ev.get("time_sec", ev.get("time", 0.0)))
        frame  = int(round(t_sec * cfg.frames_per_sec))
        col    = inst_index[inst]

        # Apply kernel, clipping to array bounds
        for ki, k_val in enumerate(kernel):
            f = frame - radius + ki
            if 0 <= f < n_frames:
                labels[f, col] = min(1.0, labels[f, col] + k_val)

    return labels


# Map common annotation shorthand to our canonical keys
_INST_ALIASES = {
    # ENST-Drums
    "bd": "kick", "bass_drum": "kick", "bass drum": "kick",
    "sd": "snare", "snare_drum": "snare", "snare drum": "snare",
    "hhc": "hihat_closed", "hh": "hihat_closed", "hi-hat": "hihat_closed",
    "chh": "hihat_closed", "cl": "hihat_closed",            # ENST closed hi-hat
    "hho": "hihat_open",
    "ohh": "hihat_open",                                     # ENST open hi-hat
    "hhp": "hihat_closed", "phh": "hihat_closed",           # pedal hihat → closed
    "t1": "tom_hi", "t2": "tom_mid", "t3": "tom_lo",
    "ft": "tom_lo", "floor_tom": "tom_lo", "floor tom": "tom_lo",
    "rc": "ride", "ride_cymbal": "ride",
    "cc": "crash", "crash_cymbal": "crash",
    "rim": "rim", "rimshot": "rim", "rim_shot": "rim",
}

def _normalise_instrument_name(name: str) -> str:
    name = name.strip().lower()
    return _INST_ALIASES.get(name, name)


# ─── Dataset ──────────────────────────────────────────────────────────────────

class DrumDataset(Dataset):
    """
    Sliding-window dataset over a collection of (spectrogram, labels) pairs.

    Each item is a tuple:
        spec   : FloatTensor  shape (1, n_mels, seq_len)  — channel-first for CNN
        labels : FloatTensor  shape (seq_len, n_instruments) — one row per frame

    Parameters
    ----------
    items : list of (audio_path, annotation_path) tuples
    cfg : MelConfig
    instruments : list of str
    augment : bool
        If True, apply random time-masking and frequency-masking (SpecAugment)
        to the spectrogram window during training.
    cache : bool
        Pre-compute and cache all spectrograms in RAM.  Disable for large datasets.
    """

    def __init__(self,
                 items: List[Tuple[str, str]],
                 cfg: MelConfig = MelConfig(),
                 instruments: List[str] = DEFAULT_INSTRUMENTS,
                 augment: bool = False,
                 cache: bool = True):
        self.cfg         = cfg
        self.instruments = instruments
        self.augment     = augment

        # Pre-compute (spec, labels) for each file
        self._specs:  List[np.ndarray] = []
        self._labels: List[np.ndarray] = []
        self._windows: List[Tuple[int, int]] = []  # (file_idx, start_frame)

        for audio_path, ann_path in items:
            try:
                spec = compute_mel(audio_path, cfg)           # (n_mels, T_file)
            except Exception as e:
                logger.warning("Skipping %s: %s", audio_path, e)
                continue

            n_frames = spec.shape[1]
            labels   = annotations_to_frames(ann_path, n_frames, cfg, instruments)

            file_idx = len(self._specs)
            if cache:
                self._specs.append(spec)
                self._labels.append(labels)

            # Register every valid window start position
            for start in range(0, n_frames - cfg.seq_len + 1, cfg.stride):
                self._windows.append((file_idx, start))

        if not cache:
            # In non-cache mode we still need to store paths
            raise NotImplementedError(
                "Non-cache mode not yet implemented. "
                "For large datasets, pre-compute spectrograms to disk and load them."
            )

        logger.info(
            "DrumDataset: %d files → %d windows  "
            "(seq_len=%d, stride=%d, instruments=%s)",
            len(self._specs), len(self._windows),
            cfg.seq_len, cfg.stride, instruments,
        )

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        file_idx, start = self._windows[idx]
        end = start + self.cfg.seq_len

        spec   = self._specs[file_idx][:, start:end].copy()    # (n_mels, seq_len)
        labels = self._labels[file_idx][start:end, :].copy()   # (seq_len, n_inst)

        if self.augment:
            spec = _spec_augment(spec, self.cfg)

        # Add channel dim: (1, n_mels, seq_len)
        spec_t   = torch.from_numpy(spec).unsqueeze(0)
        labels_t = torch.from_numpy(labels)

        return spec_t, labels_t


# ─── SpecAugment ──────────────────────────────────────────────────────────────

def _spec_augment(spec: np.ndarray, cfg: MelConfig) -> np.ndarray:
    """
    Apply SpecAugment (Park et al. 2019) to a (n_mels, seq_len) spectrogram.

    Randomly masks:
      • Up to 2 frequency bands  (each up to 10% of n_mels wide)
      • Up to 2 time segments    (each up to 10% of seq_len wide)

    Masked cells are set to the global mean of the window (≈0 after normalisation).
    """
    spec = spec.copy()
    n_mels, seq_len = spec.shape
    fill = spec.mean()

    for _ in range(2):
        # Frequency mask
        f_width = np.random.randint(0, max(1, n_mels // 10))
        f_start = np.random.randint(0, max(1, n_mels - f_width))
        spec[f_start: f_start + f_width, :] = fill

        # Time mask
        t_width = np.random.randint(0, max(1, seq_len // 10))
        t_start = np.random.randint(0, max(1, seq_len - t_width))
        spec[:, t_start: t_start + t_width] = fill

    return spec


# ─── DataLoader factory ───────────────────────────────────────────────────────

def create_dataloaders(
    items: List[Tuple[str, str]],
    cfg: MelConfig = MelConfig(),
    instruments: List[str] = DEFAULT_INSTRUMENTS,
    val_split: float = 0.15,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and validation DataLoaders from a list of (audio, annotation) pairs.

    Parameters
    ----------
    items : list of (audio_path, annotation_path)
    cfg : MelConfig
    instruments : list of str
    val_split : float
        Fraction of files (not windows) held out for validation.
    batch_size : int
    num_workers : int
        Workers for DataLoader.  Set 0 on Windows; 2-4 on Linux/macOS.
    seed : int

    Returns
    -------
    train_loader, val_loader
    """
    # Split at file level (not window level) to prevent data leakage
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(items))
    n_val   = max(1, int(len(items) * val_split))

    val_items   = [items[i] for i in indices[:n_val]]
    train_items = [items[i] for i in indices[n_val:]]

    # Training dataset: augmented, stride=1 (dense windows)
    train_cfg         = MelConfig(**cfg.__dict__)
    train_cfg.stride  = 1
    train_ds = DrumDataset(train_items, train_cfg, instruments, augment=True)

    # Validation dataset: no augmentation, stride = seq_len // 2 (50% overlap)
    val_cfg        = MelConfig(**cfg.__dict__)
    val_cfg.stride = max(1, cfg.seq_len // 2)
    val_ds = DrumDataset(val_items, val_cfg, instruments, augment=False)

    # Compute class weights for imbalanced drums (kick/snare fire < hihat)
    pos_counts = np.zeros(len(instruments))
    total      = 0
    for _, labels in zip(train_ds._specs, train_ds._labels):
        pos_counts += (labels >= 0.5).sum(axis=0)   # type: ignore[index]
        total += labels.shape[0]
    pos_weight = torch.tensor(
        (total - pos_counts) / (pos_counts + 1e-6), dtype=torch.float32
    )
    logger.info("Class positive weights: %s", dict(zip(instruments, pos_weight.tolist())))

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )

    logger.info(
        "DataLoaders: train=%d batches  val=%d batches  (batch_size=%d)",
        len(train_loader), len(val_loader), batch_size,
    )
    return train_loader, val_loader, pos_weight


# ─── Dataset scanning helpers ─────────────────────────────────────────────────

def scan_dataset_folder(root: str,
                         audio_ext: str | None = None,
                         ann_ext: str = ".json") -> List[Tuple[str, str]]:
    """
    Scan a folder for paired (audio, annotation) files.

    Expected structure (either flat or nested):
        root/
          song_a.wav  +  song_a.json
          song_b.wav  +  song_b.json
          subdir/
            song_c.wav  +  song_c.json

    Also supports a per-song folder layout:
        root/
          song_a/
            audio.mp3
            ground_truth.json

    Returns
    -------
    list of (audio_path, annotation_path) tuples
    """
    root_p = Path(root)
    pairs  = []
    seen_audio: set[Path] = set()
    extensions = [audio_ext.lower()] if audio_ext else SUPPORTED_AUDIO_EXTENSIONS

    for ext in extensions:
        for audio_p in sorted(root_p.rglob(f"*{ext}")):
            if audio_p in seen_audio:
                continue
            seen_audio.add(audio_p)

            candidates = [
                audio_p.with_suffix(ann_ext),
                audio_p.with_suffix(".txt"),
                audio_p.parent / "ground_truth.json",
                audio_p.parent / "annotation.json",
                audio_p.parent / "events.json",
            ]
            ann_p = next((candidate for candidate in candidates if candidate.exists()), None)
            if ann_p is not None:
                pairs.append((str(audio_p), str(ann_p)))
            else:
                logger.warning("No annotation found for %s — skipping.", audio_p)
    return pairs
