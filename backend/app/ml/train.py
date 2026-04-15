"""
train.py — CRNN Training Loop

Usage
─────
  python train.py --data /path/to/dataset --epochs 50 --batch 32

  # With all options
  python train.py \\
    --data     /path/to/dataset \\
    --epochs   80 \\
    --batch    32 \\
    --lr       1e-3 \\
    --seq-len  25 \\
    --n-mels   84 \\
    --instruments kick,snare,hihat_closed,hihat_open \\
    --out      checkpoints/ \\
    --device   cuda

Dataset layout expected by scan_dataset_folder():
  data/
    song_001.wav  +  song_001.json   (DrumScore JSON)
    song_002.wav  +  song_002.json
    …
  or
  data/
    song_001/
      audio.mp3
      ground_truth.json
    song_002/
      audio.mp3
      ground_truth.json

Training strategy
──────────────────
  • FocalBCELoss  — handles class imbalance (hihat >> kick/snare)
  • AdamW         — weight decay as implicit regularisation
  • OneCycleLR    — fast convergence: warm-up + cosine annealing
  • Gradient clip — prevents RNN exploding gradients
  • Early stopping — halts when val-F1 stops improving for patience epochs
  • Best-model checkpoint — saves the weights with highest macro val-F1
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data_pipeline import DEFAULT_INSTRUMENTS, MelConfig, create_dataloaders, scan_dataset_folder
from .model import CRNN, FocalBCELoss, build_model, model_summary

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── Metrics ──────────────────────────────────────────────────────────────────

def compute_frame_f1(preds: np.ndarray,
                     targets: np.ndarray,
                     threshold: float = 0.5,
                     instruments: List[str] = DEFAULT_INSTRUMENTS,
                     ) -> Dict[str, float]:
    """
    Frame-level F1 score per instrument and macro average.

    Parameters
    ----------
    preds   : (N, n_classes)  model sigmoid outputs
    targets : (N, n_classes)  binary ground-truth labels
    threshold : float         activation threshold

    Returns
    -------
    dict with keys: per-instrument keys + "macro"
    """
    binary = (preds >= threshold).astype(np.float32)
    results = {}

    for i, name in enumerate(instruments):
        tp = (binary[:, i] * targets[:, i]).sum()
        fp = (binary[:, i] * (1 - targets[:, i])).sum()
        fn = ((1 - binary[:, i]) * targets[:, i]).sum()

        p  = tp / (tp + fp + 1e-8)
        r  = tp / (tp + fn + 1e-8)
        f1 = 2 * p * r / (p + r + 1e-8)
        results[name] = float(f1)

    results["macro"] = float(np.mean(list(results.values())))
    return results


# ─── Single epoch ─────────────────────────────────────────────────────────────

def run_epoch(model: CRNN,
              loader: DataLoader,
              criterion: nn.Module,
              optimizer: Optional[torch.optim.Optimizer],
              scheduler: Optional[object],
              device: torch.device,
              instruments: List[str],
              grad_clip: float = 1.0,
              ) -> Tuple[float, Dict[str, float]]:
    """
    Run one full pass over *loader*.  If optimizer is None, run in eval mode.

    Returns
    -------
    (avg_loss, f1_dict)
    """
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_preds: List[np.ndarray]   = []
    all_targets: List[np.ndarray] = []

    with torch.set_grad_enabled(training):
        for spec, labels in loader:
            # spec:   (B, 1, n_mels, T)
            # labels: (B, T, n_classes)
            spec   = spec.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(spec)                      # (B, T, n_classes)
            loss   = criterion(logits, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            total_loss += loss.item()

            # Collect for metrics (flatten B×T into N frames)
            probs   = torch.sigmoid(logits).detach().cpu().numpy()
            targets = labels.detach().cpu().numpy()
            B, T, C = probs.shape
            all_preds.append(probs.reshape(B * T, C))
            all_targets.append(targets.reshape(B * T, C))

    avg_loss    = total_loss / len(loader)
    all_preds   = np.concatenate(all_preds,   axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    f1_dict     = compute_frame_f1(all_preds, all_targets,
                                    instruments=instruments)

    return avg_loss, f1_dict


# ─── Training loop ────────────────────────────────────────────────────────────

def train(
    data_root:   str,
    out_dir:     str         = "checkpoints",
    instruments: List[str]  = DEFAULT_INSTRUMENTS,
    epochs:      int         = 50,
    batch_size:  int         = 32,
    lr:          float       = 1e-3,
    weight_decay: float      = 1e-4,
    focal_gamma: float       = 2.0,
    seq_len:     int         = 25,
    n_mels:      int         = 84,
    hop_length:  int         = 512,
    val_split:   float       = 0.15,
    num_workers: int         = 0,
    device_str:  str         = "auto",
    patience:    int         = 12,
    seed:        int         = 42,
) -> CRNN:
    """
    Full training run.

    Parameters
    ----------
    data_root : str
        Root folder scanned by scan_dataset_folder() for paired audio/annotation files.
    out_dir : str
        Directory where checkpoints and the training log are saved.
    instruments : list of str
        Instrument keys to train on (defines output size).
    epochs : int
    batch_size : int
    lr : float             Peak learning rate for OneCycleLR.
    weight_decay : float   AdamW weight decay.
    focal_gamma : float    Focal loss γ.  0 = standard BCE.
    seq_len : int          Frames per window (must match MelConfig).
    n_mels : int           Mel bins (must match MelConfig).
    hop_length : int       STFT hop in samples.
    val_split : float      Fraction of files held out for validation.
    num_workers : int      DataLoader workers.
    device_str : str       "auto" | "cpu" | "cuda" | "mps"
    patience : int         Early-stopping patience (epochs without improvement).
    seed : int

    Returns
    -------
    Best CRNN model (loaded from checkpoint).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── Device ────────────────────────────────────────────────────────────────
    if device_str == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps"  if torch.backends.mps.is_available() else "cpu"
        )
    else:
        device = torch.device(device_str)
    logger.info("Device: %s", device)

    # Cap GPU memory at 90% to keep the desktop responsive (no-op on CPU)
    if device.type == "cuda":
        try:
            torch.cuda.set_per_process_memory_fraction(0.90, device=device)
            free, total = torch.cuda.mem_get_info(device)
            logger.info(
                "GPU memory cap: 90%% of %.1f GiB  (= %.1f GiB usable)",
                total / 1024**3, total * 0.90 / 1024**3,
            )
            # cudnn.benchmark picks the fastest conv algorithm for fixed input shapes
            torch.backends.cudnn.benchmark = True
        except Exception as exc:
            logger.warning("Could not configure GPU memory cap: %s", exc)

    # ── Output directory ──────────────────────────────────────────────────────
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # ── Dataset ───────────────────────────────────────────────────────────────
    items = scan_dataset_folder(data_root)
    if len(items) == 0:
        raise RuntimeError(
            f"No (audio, annotation) pairs found in {data_root}. "
            "Check that audio files and JSON annotations are present."
        )
    logger.info("Found %d file pairs in %s", len(items), data_root)

    mel_cfg = MelConfig(n_mels=n_mels, hop_length=hop_length, seq_len=seq_len)
    train_loader, val_loader, pos_weight = create_dataloaders(
        items, mel_cfg, instruments,
        val_split=val_split, batch_size=batch_size,
        num_workers=num_workers, seed=seed,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(n_mels=n_mels, n_classes=len(instruments),
                        seq_len=seq_len, return_logits=True).to(device)
    logger.info("\n%s", model_summary(model))

    # Save model config alongside checkpoint for reproducible inference
    model_cfg_path = out_p / "model_config.json"
    model_cfg_path.write_text(json.dumps({
        "n_mels": n_mels, "n_classes": len(instruments),
        "seq_len": seq_len, "hop_length": hop_length,
        "instruments": instruments,
    }, indent=2))

    # ── Loss, optimiser, scheduler ────────────────────────────────────────────
    criterion = FocalBCELoss(gamma=focal_gamma, pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        steps_per_epoch=len(train_loader),
        epochs=epochs,
        pct_start=0.1,       # 10% warm-up
        anneal_strategy="cos",
    )

    # ── Training state ────────────────────────────────────────────────────────
    best_val_f1   = -1.0
    epochs_no_imp = 0
    history: List[Dict] = []
    ckpt_path = out_p / "best_model.pt"

    # Optionally resume from an existing checkpoint (loads model weights only;
    # optimizer/scheduler are re-initialised, so training acts as fine-tuning).
    resume_from = globals().get("_RESUME_FROM", None)
    if resume_from and Path(resume_from).exists():
        logger.info("Resuming from checkpoint: %s", resume_from)
        _ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(_ckpt["model"])
        if "val_f1" in _ckpt and isinstance(_ckpt["val_f1"], dict):
            best_val_f1 = _ckpt["val_f1"].get("macro", -1.0)
            logger.info("Previous best macro-F1: %.4f", best_val_f1)

    header = (f"{'Epoch':>6}  {'TrainLoss':>9}  {'ValLoss':>8}  "
              + "  ".join(f"{i[:6]:>7}" for i in instruments)
              + f"  {'Macro':>7}")
    logger.info(header)
    logger.info("─" * len(header))

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_f1 = run_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, instruments,
        )
        val_loss, val_f1 = run_epoch(
            model, val_loader, criterion, None, None,
            device, instruments,
        )

        macro = val_f1["macro"]
        elapsed = time.time() - t0

        # Per-instrument F1 display
        f1_str = "  ".join(f"{val_f1[i]:>7.3f}" for i in instruments)
        logger.info(
            f"{epoch:>6}  {train_loss:>9.4f}  {val_loss:>8.4f}  {f1_str}  {macro:>7.3f}"
            f"  ({elapsed:.1f}s)"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "val_loss": val_loss,
            "val_f1": val_f1,
        })

        # ── Checkpoint ────────────────────────────────────────────────────────
        if macro > best_val_f1:
            best_val_f1   = macro
            epochs_no_imp = 0
            torch.save({
                "epoch":   epoch,
                "model":   model.state_dict(),
                "val_f1":  val_f1,
                "cfg":     model.cfg,
            }, ckpt_path)
            logger.info(f"  ✓ New best  macro-F1={macro:.4f}  → {ckpt_path}")
        else:
            epochs_no_imp += 1
            if epochs_no_imp >= patience:
                logger.info(
                    "Early stopping after %d epochs without improvement.", patience
                )
                break

    # Save training history
    (out_p / "history.json").write_text(json.dumps(history, indent=2))
    logger.info("Training complete.  Best val macro-F1: %.4f", best_val_f1)

    # Load and return best weights
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.return_logits = False   # switch to probability mode for inference
    return model


# ─── CLI ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train.py",
        description="Train CRNN drum transcription model",
    )
    p.add_argument("--data",        required=True,  help="Dataset root directory")
    p.add_argument("--out",         default="checkpoints", help="Checkpoint output dir")
    p.add_argument("--instruments", default=",".join(DEFAULT_INSTRUMENTS),
                   help="Comma-separated instrument keys")
    p.add_argument("--epochs",      type=int,   default=50)
    p.add_argument("--batch",       type=int,   default=32)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--focal-gamma", type=float, default=2.0,
                   help="Focal loss gamma. 0 = standard BCE")
    p.add_argument("--seq-len",     type=int,   default=25,
                   help="Frames per training window")
    p.add_argument("--n-mels",      type=int,   default=84)
    p.add_argument("--hop-length",  type=int,   default=512)
    p.add_argument("--val-split",   type=float, default=0.15)
    p.add_argument("--workers",     type=int,   default=0)
    p.add_argument("--device",      default="auto",
                   help="auto | cpu | cuda | mps")
    p.add_argument("--patience",    type=int,   default=12)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--resume",      default=None,
                   help="Path to an existing .pt checkpoint to resume from (loads weights only; "
                        "optimizer/scheduler restart — acts as fine-tuning)")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.resume:
        # Expose to train() via module-global lookup
        globals()["_RESUME_FROM"] = args.resume
    train(
        data_root=args.data,
        out_dir=args.out,
        instruments=args.instruments.split(","),
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        weight_decay=args.weight_decay,
        focal_gamma=args.focal_gamma,
        seq_len=args.seq_len,
        n_mels=args.n_mels,
        hop_length=args.hop_length,
        val_split=args.val_split,
        num_workers=args.workers,
        device_str=args.device,
        patience=args.patience,
        seed=args.seed,
    )
