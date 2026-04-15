"""
tune_thresholds.py — Grid-search per-instrument thresholds for v3 CRNN.

Runs inference ONCE per song to get raw activation curves, caches them,
then sweeps thresholds cheaply in pure numpy.

Usage (inside container):
  cd /backend && python3 tune_thresholds.py
"""
import json
import sys
import logging
import pickle
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

DATASET     = Path("/tmp/scratch/benchmark_dataset")
STEMS_ROOT  = DATASET / "benchmark_results/py3_rule/stems"
CHECKPOINT  = Path("/backend/checkpoints_v3/best_model.pt")
CACHE_PATH  = Path("/tmp/scratch/v3_activations.pkl")

TOLERANCE_MS = 50
MIN_GAP_SEC  = 0.030

sys.path.insert(0, "/backend")
from app.ml.infer import DrumInference
from app.ml.data_pipeline import compute_mel


# ── Activation extraction (replicates DrumInference.predict internals) ────────

def run_activations(engine: DrumInference, audio_path: str) -> np.ndarray:
    """Return raw (n_frames, n_classes) activation curve averaged over windows."""
    spec = compute_mel(audio_path, engine.mel_cfg)
    n_mels, n_frames = spec.shape
    seq_len = engine.mel_cfg.seq_len
    stride  = max(1, seq_len // 2)

    activation   = np.zeros((n_frames, len(engine.instruments)), dtype=np.float64)
    window_count = np.zeros(n_frames, dtype=np.float64)

    pad_right = seq_len
    spec_pad  = np.pad(spec, ((0, 0), (0, pad_right)), mode="edge")

    with torch.no_grad():
        for start in range(0, n_frames, stride):
            end    = start + seq_len
            window = spec_pad[:, start:end]
            if window.shape[1] < seq_len:
                break
            x = torch.from_numpy(window).unsqueeze(0).unsqueeze(0).to(engine.device)
            probs = engine.model(x).squeeze(0).cpu().numpy()
            valid_end = min(start + seq_len, n_frames)
            valid_len = valid_end - start
            activation[start:valid_end] += probs[:valid_len]
            window_count[start:valid_end] += 1.0

    window_count = np.maximum(window_count, 1.0)
    return activation / window_count[:, None]


def activations_to_event_times(curve: np.ndarray, threshold: float,
                                fps: float) -> np.ndarray:
    """Apply threshold + rising-edge detection + min-gap suppression. Returns times (seconds)."""
    binary = (curve >= threshold).astype(np.uint8)
    diff = np.diff(binary, prepend=0)
    onset_frames = np.where(diff > 0)[0]

    times = []
    last_t = -999.0
    for f in onset_frames:
        # Find peak within up to 15-frame active run for accurate onset time
        run_end = min(len(curve), f + 15)
        peak_f = f + int(np.argmax(curve[f:run_end]))
        t = peak_f / fps
        if t - last_t < MIN_GAP_SEC:
            continue
        last_t = t
        times.append(t)
    return np.array(times)


# ── GT loading (same as eval_crnn.py) ────────────────────────────────────────

def load_gt_events(gt_path: Path):
    data = json.loads(gt_path.read_text())
    events = data if isinstance(data, list) else data.get("events", [])
    out = []
    for e in events:
        inst = e.get("instrument", "")
        if inst in ("hihat_closed", "hihat_open", "hhc", "hho", "hhp", "hh"):
            inst = "hihat"
        elif inst in ("bd", "bass_drum"):
            inst = "kick"
        elif inst in ("sd", "snare_drum"):
            inst = "snare"
        out.append({"instrument": inst, "time_sec": float(e.get("time_sec", e.get("time", 0)))})
    return out


def match_events(gt_times: np.ndarray, pred_times: np.ndarray, tol: float = 0.05):
    """Greedy nearest matching."""
    tp = 0
    used = set()
    for gt in gt_times:
        best_i, best_d = None, tol + 1
        for i, pt in enumerate(pred_times):
            if i in used:
                continue
            d = abs(gt - pt)
            if d < best_d:
                best_d, best_i = d, i
        if best_i is not None and best_d <= tol:
            tp += 1
            used.add(best_i)
    fp = len(pred_times) - len(used)
    fn = len(gt_times) - tp
    return tp, fp, fn


def f1(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * p * r / (p + r) if (p + r) else 0.0


# ── Step 1: Build / load activation cache ────────────────────────────────────

if CACHE_PATH.exists():
    log.info("Loading cached activations from %s", CACHE_PATH)
    with open(CACHE_PATH, "rb") as f:
        cache = pickle.load(f)
    fps = cache["fps"]
    instruments = cache["instruments"]
    songs = cache["songs"]  # [(slug, activation, gt_by_inst), ...]
    log.info("Loaded %d songs from cache.", len(songs))
else:
    log.info("Loading CRNN checkpoint: %s", CHECKPOINT)
    engine = DrumInference(str(CHECKPOINT), device="cpu")
    fps = engine.mel_cfg.frames_per_sec
    instruments = engine.instruments

    song_dirs = sorted(d for d in STEMS_ROOT.iterdir() if d.is_dir())
    songs = []
    for i, song_dir in enumerate(song_dirs):
        slug = song_dir.name
        drum_files = list(song_dir.rglob("drums.wav"))
        gt_path = DATASET / slug / "ground_truth.json"
        if not drum_files or not gt_path.exists():
            log.warning("SKIP %s", slug)
            continue

        log.info("[%d/%d] %s — computing activation", i + 1, len(song_dirs), slug)
        act = run_activations(engine, str(drum_files[0]))

        gt_events = load_gt_events(gt_path)
        gt_by_inst = {"kick": [], "snare": [], "hihat": []}
        for e in gt_events:
            if e["instrument"] in gt_by_inst:
                gt_by_inst[e["instrument"]].append(e["time_sec"])
        gt_by_inst = {k: np.array(sorted(v)) for k, v in gt_by_inst.items()}

        songs.append((slug, act.astype(np.float32), gt_by_inst))

    with open(CACHE_PATH, "wb") as f:
        pickle.dump({"fps": fps, "instruments": instruments, "songs": songs}, f)
    log.info("Cached activations for %d songs → %s", len(songs), CACHE_PATH)

log.info("Model instruments: %s  fps=%.3f", instruments, fps)


# ── Step 2: Threshold sweep ──────────────────────────────────────────────────

# Map model instrument index → our eval bucket
# Model outputs 4 classes: kick, snare, hihat_closed, hihat_open
idx_kick  = instruments.index("kick")
idx_snare = instruments.index("snare")
idx_hhc   = instruments.index("hihat_closed")
idx_hho   = instruments.index("hihat_open")

def eval_thresholds(t_kick: float, t_snare: float, t_hhc: float, t_hho: float):
    """Aggregate TP/FP/FN across all songs at the given threshold combo."""
    agg = {"kick": [0, 0, 0], "snare": [0, 0, 0], "hihat": [0, 0, 0]}
    for slug, act, gt in songs:
        # Kick
        pred_k = activations_to_event_times(act[:, idx_kick], t_kick, fps)
        tp, fp, fn = match_events(gt["kick"], pred_k)
        agg["kick"][0] += tp; agg["kick"][1] += fp; agg["kick"][2] += fn
        # Snare
        pred_s = activations_to_event_times(act[:, idx_snare], t_snare, fps)
        tp, fp, fn = match_events(gt["snare"], pred_s)
        agg["snare"][0] += tp; agg["snare"][1] += fp; agg["snare"][2] += fn
        # Hihat = union of closed + open (with min-gap suppression across both)
        pred_hc = activations_to_event_times(act[:, idx_hhc], t_hhc, fps)
        pred_ho = activations_to_event_times(act[:, idx_hho], t_hho, fps)
        pred_h = np.sort(np.concatenate([pred_hc, pred_ho]))
        # Suppress close duplicates across the merged stream
        keep = []
        last = -999.0
        for t in pred_h:
            if t - last >= MIN_GAP_SEC:
                keep.append(t)
                last = t
        pred_h = np.array(keep)
        tp, fp, fn = match_events(gt["hihat"], pred_h)
        agg["hihat"][0] += tp; agg["hihat"][1] += fp; agg["hihat"][2] += fn
    return agg


def macro_f1(agg):
    return np.mean([f1(*agg[i]) for i in ("kick", "snare", "hihat")])


# ── Independent per-instrument sweep ─────────────────────────────────────────

grid = np.round(np.arange(0.25, 0.80, 0.025), 3)

log.info("Threshold grid: %s", grid.tolist())

# Kick
log.info("━━━ Sweeping kick ━━━")
best = (-1, None)
for t in grid:
    agg = {"kick": [0, 0, 0]}
    for slug, act, gt in songs:
        pred = activations_to_event_times(act[:, idx_kick], t, fps)
        tp, fp, fn = match_events(gt["kick"], pred)
        agg["kick"][0] += tp; agg["kick"][1] += fp; agg["kick"][2] += fn
    fscore = f1(*agg["kick"])
    p = agg["kick"][0] / max(1, agg["kick"][0] + agg["kick"][1])
    r = agg["kick"][0] / max(1, agg["kick"][0] + agg["kick"][2])
    log.info("  kick  t=%.3f  P=%.3f  R=%.3f  F1=%.4f", t, p, r, fscore)
    if fscore > best[0]:
        best = (fscore, t)
best_kick = best[1]
log.info("▶ Best kick threshold: %.3f (F1=%.4f)", best[1], best[0])

# Snare
log.info("━━━ Sweeping snare ━━━")
best = (-1, None)
for t in grid:
    agg = {"snare": [0, 0, 0]}
    for slug, act, gt in songs:
        pred = activations_to_event_times(act[:, idx_snare], t, fps)
        tp, fp, fn = match_events(gt["snare"], pred)
        agg["snare"][0] += tp; agg["snare"][1] += fp; agg["snare"][2] += fn
    fscore = f1(*agg["snare"])
    p = agg["snare"][0] / max(1, agg["snare"][0] + agg["snare"][1])
    r = agg["snare"][0] / max(1, agg["snare"][0] + agg["snare"][2])
    log.info("  snare t=%.3f  P=%.3f  R=%.3f  F1=%.4f", t, p, r, fscore)
    if fscore > best[0]:
        best = (fscore, t)
best_snare = best[1]
log.info("▶ Best snare threshold: %.3f (F1=%.4f)", best[1], best[0])

# Hihat — joint 2D sweep over (hhc, hho)
log.info("━━━ Sweeping hihat (hhc × hho 2D) ━━━")
best = (-1, None, None)
for thc in grid:
    for tho in grid:
        agg = {"hihat": [0, 0, 0]}
        for slug, act, gt in songs:
            pred_hc = activations_to_event_times(act[:, idx_hhc], thc, fps)
            pred_ho = activations_to_event_times(act[:, idx_hho], tho, fps)
            pred_h = np.sort(np.concatenate([pred_hc, pred_ho]))
            keep = []; last = -999.0
            for t in pred_h:
                if t - last >= MIN_GAP_SEC:
                    keep.append(t); last = t
            pred_h = np.array(keep)
            tp, fp, fn = match_events(gt["hihat"], pred_h)
            agg["hihat"][0] += tp; agg["hihat"][1] += fp; agg["hihat"][2] += fn
        fscore = f1(*agg["hihat"])
        if fscore > best[0]:
            best = (fscore, thc, tho)
best_hhc, best_hho = best[1], best[2]
log.info("▶ Best hihat thresholds: hhc=%.3f  hho=%.3f  (F1=%.4f)",
         best_hhc, best_hho, best[0])


# ── Final evaluation at tuned thresholds ─────────────────────────────────────

print("\n" + "=" * 60)
print("  v3 THRESHOLD TUNING — FINAL RESULT")
print("=" * 60)
print(f"  Tuned thresholds:")
print(f"    kick         = {best_kick:.3f}")
print(f"    snare        = {best_snare:.3f}")
print(f"    hihat_closed = {best_hhc:.3f}")
print(f"    hihat_open   = {best_hho:.3f}")
print()

agg = eval_thresholds(best_kick, best_snare, best_hhc, best_hho)
print(f"  {'Instrument':<12} {'Precision':>9} {'Recall':>8} {'F1':>8}   TP    FP    FN")
print(f"  {'-'*12} {'-'*9} {'-'*8} {'-'*8}  {'-'*5} {'-'*5} {'-'*5}")
f1s = []
for inst in ("kick", "snare", "hihat"):
    tp, fp, fn = agg[inst]
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    fscore = f1(tp, fp, fn)
    f1s.append(fscore)
    print(f"  {inst:<12} {p:>9.4f} {r:>8.4f} {fscore:>8.4f}  {tp:>5} {fp:>5} {fn:>5}")
macro = np.mean(f1s)
print(f"  {'─'*60}")
print(f"  {'MACRO':<12} {'':>9} {'':>8} {macro:>8.4f}")
print()
print(f"  v3 default (untuned):  F1 = 0.4265")
print(f"  v3 tuned:              F1 = {macro:.4f}")
print(f"  Δ from tuning:         {macro - 0.4265:+.4f}")
print(f"  Δ from rule baseline:  {macro - 0.0937:+.4f}")
print("=" * 60)
