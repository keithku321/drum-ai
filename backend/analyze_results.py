"""Analyze benchmark results from inside the container."""
import json, os, shutil

OUTPUT  = '/tmp/benchmark_dataset/benchmark_results/py3_rule'
REPORTS = OUTPUT + '/reports'

# ── Verify reports are readable ───────────────────────────────────────────────
bad = []
for fname in sorted(os.listdir(REPORTS)):
    try:
        json.load(open(f'{REPORTS}/{fname}'))
    except Exception as e:
        bad.append((fname, str(e)))

if bad:
    print(f'WARNING: {len(bad)} report(s) unreadable:')
    for f, e in bad:
        print(f'  {f}: {e}')
    raise SystemExit(1)

# ── Load all 30 reports ───────────────────────────────────────────────────────
songs = []
agg   = {}
for fname in sorted(os.listdir(REPORTS)):
    r = json.load(open(f'{REPORTS}/{fname}'))
    songs.append({
        'slug': r['slug'],
        'f1':   r['macro_avg']['f1'],
        'p':    r['macro_avg']['precision'],
        'rec':  r['macro_avg']['recall'],
        'gt':   r['ground_truth_events'],
        'pred': r['prediction_events'],
        'per':  r['per_instrument'],
    })
    for inst, v in r['per_instrument'].items():
        agg.setdefault(inst, {'tp': 0, 'fp': 0, 'fn': 0})
        agg[inst]['tp'] += v.get('tp', 0)
        agg[inst]['fp'] += v.get('fp', 0)
        agg[inst]['fn'] += v.get('fn', 0)

# ── Per-instrument aggregate ──────────────────────────────────────────────────
print('=== PER-INSTRUMENT (aggregated from 30 reports) ===')
f1s = []
for inst in ['kick', 'snare', 'hihat']:
    if inst not in agg:
        print(f'  {inst:6s}  (not present in any report)')
        continue
    tp, fp, fn = agg[inst]['tp'], agg[inst]['fp'], agg[inst]['fn']
    p  = tp / (tp + fp) if (tp + fp) else 0.0
    r2 = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r2 / (p + r2) if (p + r2) else 0.0
    f1s.append(f1)
    print(f'  {inst:6s}  P={p:.4f}  R={r2:.4f}  F1={f1:.4f}  TP={tp:5d}  FP={fp:6d}  FN={fn:5d}')
macro = sum(f1s) / len(f1s) if f1s else 0.0
print(f'  {"macro":6s}  F1={macro:.4f}')

# ── Per-song table ────────────────────────────────────────────────────────────
print()
print('=== PER-SONG (sorted by macro F1) ===')
for sg in sorted(songs, key=lambda x: x['f1']):
    kf = sg['per'].get('kick',  {}).get('f1', None)
    sf = sg['per'].get('snare', {}).get('f1', None)
    hf = sg['per'].get('hihat', {}).get('f1', None)
    kfs = f'{kf:.3f}' if kf is not None else ' -- '
    sfs = f'{sf:.3f}' if sf is not None else ' -- '
    hfs = f'{hf:.3f}' if hf is not None else ' -- '
    print(f'  {sg["slug"]:<45s}  macro={sg["f1"]:.4f}  kick={kfs}  snare={sfs}  hihat={hfs}  GT={sg["gt"]:4d}')

# ── Summary stats ─────────────────────────────────────────────────────────────
print()
print('=== SUMMARY ===')
print(f'Total songs        : {len(songs)}')
print(f'Songs with GT > 0  : {sum(1 for s in songs if s["gt"] > 0)}')
print(f'Songs with hihat   : {sum(1 for s in songs if "hihat" in s["per"])}')
print(f'Mean song macro F1 : {sum(s["f1"] for s in songs) / len(songs):.4f}')
best  = max(songs, key=lambda x: x['f1'])
worst = min((s for s in songs if s['gt'] > 0), key=lambda x: x['f1'])
print(f'Best  song         : {best["slug"]}  F1={best["f1"]:.4f}')
print(f'Worst song (GT>0)  : {worst["slug"]}  F1={worst["f1"]:.4f}')

# ── Copy clean output to /backend/py3_rule_final (ASCII path, no truncation) ──
dst = '/backend/py3_rule_final'
if os.path.exists(dst):
    shutil.rmtree(dst)
shutil.copytree(OUTPUT, dst, ignore=shutil.ignore_patterns('stems'))
print()
print(f'Clean output written to {dst}')
print(f'  reports : {len(os.listdir(dst+"/reports"))} files')
print(f'  plots   : {len(os.listdir(dst+"/plots"))} files')
print(f'  summary : {"EXISTS" if os.path.exists(dst+"/summary.json") else "MISSING"}')
