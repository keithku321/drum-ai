"""
eval_crnn.py — Standalone CRNN benchmark using pre-separated drum stems.

Reads drum stems from py3_rule/stems (already separated by Demucs),
runs CRNN transcription, evaluates against ground truth, prints results.

Usage (inside container):
  cd /backend && python3 eval_crnn.py
"""
import json
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

DATASET     = Path("/tmp/scratch/benchmark_dataset")
STEMS_ROOT  = DATASET / "benchmark_results/py3_rule/stems"
OUT_DIR     = DATASET / "benchmark_results/crnn"
REPORTS_DIR = OUT_DIR / "reports"
PREDS_DIR   = OUT_DIR / "predictions"
CHECKPOINT  = Path("/backend/checkpoints_v3/best_model.pt")

TOLERANCE_MS = 50
INSTRUMENTS  = ["kick", "snare", "hihat"]

# ── Load CRNN model ────────────────────────────────────────────────────────────

sys.path.insert(0, "/backend")
from app.ml.infer import DrumInference

log.info("Loading CRNN checkpoint: %s", CHECKPOINT)
engine = DrumInference(str(CHECKPOINT), device="cpu")

# ── Evaluator helpers (mirrors benchmark_eval logic) ──────────────────────────

def load_gt_events(gt_path: Path):
    data = json.loads(gt_path.read_text())
    if isinstance(data, list):
        events = data
    else:
        events = data.get("events", [])
    # normalise hihat variants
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

def match_events(gt, pred, tol_sec=0.05):
    """Simple greedy matching: each GT event matched to nearest unmatched pred."""
    tp = fp = fn = 0
    used = set()
    for g in gt:
        best_i, best_d = None, tol_sec + 1
        for i, p in enumerate(pred):
            if i in used:
                continue
            d = abs(g["time_sec"] - p["time_sec"])
            if d < best_d:
                best_d, best_i = d, i
        if best_i is not None and best_d <= tol_sec:
            tp += 1
            used.add(best_i)
        else:
            fn += 1
    fp = len(pred) - len(used)
    return tp, fp, fn

def f1_from_tpfpfn(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f

# ── Main loop ─────────────────────────────────────────────────────────────────

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
PREDS_DIR.mkdir(parents=True, exist_ok=True)

song_dirs = sorted(d for d in STEMS_ROOT.iterdir() if d.is_dir())
agg = {inst: {"tp": 0, "fp": 0, "fn": 0} for inst in INSTRUMENTS}
done = 0

for song_dir in song_dirs:
    slug = song_dir.name

    # Find drum stem
    drum_files = list(song_dir.rglob("drums.wav"))
    if not drum_files:
        log.warning("SKIP %s — no drums.wav in %s", slug, song_dir)
        continue

    drum_path = str(drum_files[0])

    # Find ground truth
    gt_path = DATASET / slug / "ground_truth.json"
    if not gt_path.exists():
        log.warning("SKIP %s — no ground_truth.json", slug)
        continue

    # Transcribe with CRNN
    log.info("[%d/%d] %s", done + 1, len(song_dirs), slug)
    try:
        events = engine.predict(drum_path)
    except Exception as exc:
        log.error("CRNN failed on %s: %s", slug, exc)
        continue

    # Save prediction JSON
    pred_data = {
        "meta": {"slug": slug},
        "events": [
            {"instrument": e.instrument, "time_sec": e.time_sec, "velocity": e.velocity}
            for e in events
        ],
    }
    (PREDS_DIR / f"{slug}.json").write_text(json.dumps(pred_data, indent=2))

    # Group predicted events by instrument (normalise hihat variants)
    pred_by_inst = {inst: [] for inst in INSTRUMENTS}
    for e in events:
        inst = e.instrument
        if inst in ("hihat_closed", "hihat_open"):
            inst = "hihat"
        if inst in pred_by_inst:
            pred_by_inst[inst].append({"time_sec": e.time_sec})

    # Group GT events by instrument
    gt_events = load_gt_events(gt_path)
    gt_by_inst = {inst: [] for inst in INSTRUMENTS}
    for e in gt_events:
        if e["instrument"] in gt_by_inst:
            gt_by_inst[e["instrument"]].append(e)

    # Evaluate per instrument
    report = {"slug": slug, "per_instrument": {}, "crnn_events": len(events)}
    for inst in INSTRUMENTS:
        tp, fp, fn = match_events(gt_by_inst[inst], pred_by_inst[inst], TOLERANCE_MS / 1000)
        p, r, f = f1_from_tpfpfn(tp, fp, fn)
        report["per_instrument"][inst] = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}
        agg[inst]["tp"] += tp
        agg[inst]["fp"] += fp
        agg[inst]["fn"] += fn

    (REPORTS_DIR / f"{slug}.json").write_text(json.dumps(report, indent=2))
    done += 1

# ── Summary ───────────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  CRNN BENCHMARK RESULTS")
print("=" * 55)
print(f"  Songs evaluated: {done}/{len(song_dirs)}")
print()

f1s = []
print(f"  {'Instrument':<12} {'Precision':>9} {'Recall':>8} {'F1':>8}   TP    FP    FN")
print(f"  {'-'*12} {'-'*9} {'-'*8} {'-'*8}  {'-'*4}  {'-'*4}  {'-'*4}")
for inst in INSTRUMENTS:
    a = agg[inst]
    p, r, f = f1_from_tpfpfn(a["tp"], a["fp"], a["fn"])
    f1s.append(f)
    print(f"  {inst:<12} {p:>9.4f} {r:>8.4f} {f:>8.4f}  {a['tp']:>4}  {a['fp']:>4}  {a['fn']:>4}")

macro = sum(f1s) / len(f1s) if f1s else 0.0
print(f"  {'─'*55}")
print(f"  {'MACRO':<12} {'':>9} {'':>8} {macro:>8.4f}")
print()
print("  Rule-based baseline:  P=0.1033  R=0.0940  F1=0.0937")
print(f"  CRNN improvement:    {'▲' if macro > 0.0937 else '▼'}  {macro - 0.0937:+.4f}")
print("=" * 55)
