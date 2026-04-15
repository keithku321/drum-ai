"""
eval_holdout.py — Evaluate a CRNN checkpoint on ONLY the held-out benchmark songs.

Used to verify v4 generalizes beyond its training set (v3's 0.64 F1 was
partially memorization of the 30 training-set benchmark songs).

Usage (inside container):
  cd /backend && python3 eval_holdout.py --checkpoint /backend/checkpoints_v4/best_model.pt
"""
import argparse
import json
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

HOLDOUT_SLUGS = [
    "003_aizo",
    "009_los_los_los",
    "014_koyoi_tsuki_no_yakata_nite",
    "019_goodbye_sengen",
    "024_seishun_complex",
    "028_hokoritakai_idol",
]

DATASET     = Path("/tmp/scratch/benchmark_dataset")
STEMS_ROOT  = DATASET / "benchmark_results/py3_rule/stems"
TOLERANCE_MS = 50
INSTRUMENTS  = ["kick", "snare", "hihat"]

sys.path.insert(0, "/backend")
from app.ml.infer import DrumInference, DEFAULT_THRESHOLDS


# ── helpers (copied from eval_crnn.py) ────────────────────────────────────────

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


def match_events(gt, pred, tol_sec=0.05):
    tp = 0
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
    fp = len(pred) - len(used)
    fn = len(gt) - tp
    return tp, fp, fn


def f1_from_tpfpfn(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


# ── main ──────────────────────────────────────────────────────────────────────

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--label", default=None, help="Short label for output header (e.g. 'v4')")
args = ap.parse_args()

label = args.label or Path(args.checkpoint).parent.name

log.info("Loading checkpoint: %s", args.checkpoint)
log.info("Using tuned thresholds: %s",
         {k: DEFAULT_THRESHOLDS[k] for k in ("kick", "snare", "hihat_closed", "hihat_open")})
engine = DrumInference(args.checkpoint, device="cpu")

agg = {inst: {"tp": 0, "fp": 0, "fn": 0} for inst in INSTRUMENTS}
per_song = []

for i, slug in enumerate(HOLDOUT_SLUGS):
    song_dir = STEMS_ROOT / slug
    drum_files = list(song_dir.rglob("drums.wav"))
    gt_path = DATASET / slug / "ground_truth.json"
    if not drum_files or not gt_path.exists():
        log.warning("SKIP %s — missing files", slug)
        continue

    log.info("[%d/%d] %s", i + 1, len(HOLDOUT_SLUGS), slug)
    events = engine.predict(str(drum_files[0]))

    pred_by_inst = {inst: [] for inst in INSTRUMENTS}
    for e in events:
        inst = "hihat" if e.instrument in ("hihat_closed", "hihat_open") else e.instrument
        if inst in pred_by_inst:
            pred_by_inst[inst].append({"time_sec": e.time_sec})

    gt_events = load_gt_events(gt_path)
    gt_by_inst = {inst: [] for inst in INSTRUMENTS}
    for e in gt_events:
        if e["instrument"] in gt_by_inst:
            gt_by_inst[e["instrument"]].append(e)

    song_f1s = []
    for inst in INSTRUMENTS:
        tp, fp, fn = match_events(gt_by_inst[inst], pred_by_inst[inst], TOLERANCE_MS / 1000)
        p, r, f = f1_from_tpfpfn(tp, fp, fn)
        song_f1s.append(f)
        agg[inst]["tp"] += tp
        agg[inst]["fp"] += fp
        agg[inst]["fn"] += fn
    per_song.append((slug, sum(song_f1s) / 3))


# ── summary ──────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(f"  HOLDOUT EVAL — {label}   ({len(per_song)} songs)")
print("=" * 60)
print(f"  {'Instrument':<12} {'Precision':>9} {'Recall':>8} {'F1':>8}   TP    FP    FN")
print(f"  {'-'*12} {'-'*9} {'-'*8} {'-'*8}  {'-'*4}  {'-'*4}  {'-'*4}")
f1s = []
for inst in INSTRUMENTS:
    a = agg[inst]
    p, r, f = f1_from_tpfpfn(a["tp"], a["fp"], a["fn"])
    f1s.append(f)
    print(f"  {inst:<12} {p:>9.4f} {r:>8.4f} {f:>8.4f}  {a['tp']:>4}  {a['fp']:>4}  {a['fn']:>4}")
macro = sum(f1s) / len(f1s) if f1s else 0.0
print(f"  {'─'*60}")
print(f"  {'MACRO':<12} {'':>9} {'':>8} {macro:>8.4f}")
print()
print(f"  Per-song macro-F1:")
for slug, sf in per_song:
    print(f"    {slug:<35}  F1={sf:.4f}")
print()
print(f"  Rule baseline: 0.0937   v3 (all 30 songs, leaky): 0.6386")
print(f"  {label} holdout: {macro:.4f}")
print("=" * 60)
