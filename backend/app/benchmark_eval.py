#!/usr/bin/env python3
"""
benchmark_eval.py — DrumAI Benchmark Evaluator
═══════════════════════════════════════════════════════════════════════════════

Compares a Ground Truth DrumScore JSON against a model prediction JSON.

Outputs
-------
  • Per-instrument Precision / Recall / F1  (focused on Kick, Snare, Hi-hat)
  • Full Confusion Matrix (all instrument classes, including Miss / False Alarm)
  • Optional PNG heatmap  (--plot confusion.png)
  • Optional JSON report  (--output report.json)

Matching methodology
--------------------
  Events are matched using the **Hungarian (optimal bipartite) algorithm**
  applied to the full (GT × Pred) cost matrix.  Cost = |Δt| if ≤ tolerance,
  else ∞.  Matching is instrument-agnostic so that cross-instrument confusions
  appear correctly in the matrix (e.g. a GT snare matched to a predicted tom).

  This follows the MIREX ADT evaluation protocol (tolerance ±50 ms).

Usage
-----
  python benchmark_eval.py ground_truth.json prediction.json [options]

  python benchmark_eval.py gt.json pred.json --tolerance 50 --plot cm.png
  python benchmark_eval.py gt.json pred.json --group-hihats --output report.json
  python benchmark_eval.py gt.json pred.json --instruments kick,snare,hihat

Options
-------
  --tolerance   MS   Match window in milliseconds, ±  (default: 50)
  --instruments STR  Comma-separated instrument keys for the P/R/F1 table.
                     Default: kick,snare,hihat_closed,hihat_open
  --group-hihats     Merge hihat_closed + hihat_open into a single "hihat" class
                     in both the metrics table and the confusion matrix.
  --min-confidence F Only evaluate prediction events with confidence ≥ F (0-1).
  --plot        PATH Save confusion matrix heatmap as a PNG file.
  --output      PATH Save full report as a JSON file.
  --no-color         Plain text output (no ANSI colours).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# ── Optional dependencies ─────────────────────────────────────────────────────

try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("[warn] scipy not found — falling back to greedy matching "
          "(install scipy for optimal results).", file=sys.stderr)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ─── Instrument catalogue ─────────────────────────────────────────────────────
# Canonical display names used in tables and plot axes.
# Keys must match the "instrument" field in DrumScore JSON events.

INSTRUMENT_LABELS: Dict[str, str] = {
    "kick":         "Kick",
    "snare":        "Snare",
    "rim":          "Rim",
    "hihat_closed": "HH Closed",
    "hihat_open":   "HH Open",
    "hihat":        "Hi-hat",       # merged label (--group-hihats)
    "crash":        "Crash",
    "ride":         "Ride",
    "tom_hi":       "Tom Hi",
    "tom_mid":      "Tom Mid",
    "tom_lo":       "Tom Lo",
}

# Default instrument order for confusion matrix rows/cols
INSTRUMENT_ORDER = [
    "kick", "snare", "rim",
    "hihat_closed", "hihat_open",
    "crash", "ride",
    "tom_hi", "tom_mid", "tom_lo",
]

# Hihat merge map: both variants → "hihat"
HIHAT_MERGE = {"hihat_closed": "hihat", "hihat_open": "hihat"}

# Special row/column labels in the confusion matrix
MISS_LABEL  = "__miss__"     # GT event with no matching prediction
FA_LABEL    = "__fa__"       # Prediction with no matching GT event

# ─── Data structures ──────────────────────────────────────────────────────────

@dataclass
class Event:
    instrument: str
    time_sec: float
    confidence: float = 1.0
    velocity: int = 100


@dataclass
class MatchResult:
    """One matched (gt, pred) pair or an unmatched single event."""
    gt:    Optional[Event]
    pred:  Optional[Event]
    delta_ms: Optional[float]   # |gt.time - pred.time| × 1000, if matched

    @property
    def is_tp(self) -> bool:
        return self.gt is not None and self.pred is not None and \
               self.gt.instrument == self.pred.instrument

    @property
    def is_miss(self) -> bool:
        return self.pred is None

    @property
    def is_false_alarm(self) -> bool:
        return self.gt is None

# ─── I/O helpers ──────────────────────────────────────────────────────────────

def load_events(path: str,
                min_confidence: float = 0.0,
                group_hihats: bool = False) -> List[Event]:
    """
    Load events from a DrumScore JSON file.

    Accepts two formats:
      1. Full DrumScore: {"meta": {...}, "events": [...]}
      2. Bare list:      [{"instrument": "kick", "time_sec": 0.0}, ...]

    Parameters
    ----------
    path : str
        Path to JSON file.
    min_confidence : float
        Discard prediction events below this confidence threshold.
    group_hihats : bool
        Remap hihat_closed / hihat_open → "hihat".
    """
    raw = json.loads(Path(path).read_text())

    if isinstance(raw, list):
        raw_events = raw
    elif isinstance(raw, dict) and "events" in raw:
        raw_events = raw["events"]
    else:
        raise ValueError(
            f"{path}: expected a DrumScore dict with 'events' key, or a bare list."
        )

    events: List[Event] = []
    for ev in raw_events:
        instrument = ev.get("instrument", "unknown")
        time_sec   = float(ev.get("time_sec", ev.get("time", 0.0)))
        confidence = float(ev.get("confidence", 1.0))
        velocity   = int(ev.get("velocity", 100))

        if confidence < min_confidence:
            continue

        if group_hihats and instrument in HIHAT_MERGE:
            instrument = HIHAT_MERGE[instrument]

        events.append(Event(
            instrument=instrument,
            time_sec=time_sec,
            confidence=confidence,
            velocity=velocity,
        ))

    return sorted(events, key=lambda e: e.time_sec)


# ─── Matching ──────────────────────────────────────────────────────────────────

def _greedy_match(gt_times: np.ndarray,
                  pred_times: np.ndarray,
                  tolerance_sec: float) -> List[Tuple[int, int]]:
    """
    Fallback greedy matcher when scipy is unavailable.
    Sorts all candidate pairs by |Δt|, matches closest first.
    """
    pairs = []
    for i, gt_t in enumerate(gt_times):
        for j, pr_t in enumerate(pred_times):
            dt = abs(gt_t - pr_t)
            if dt <= tolerance_sec:
                pairs.append((dt, i, j))

    pairs.sort()
    matched_gt:   set[int] = set()
    matched_pred: set[int] = set()
    result = []
    for _, i, j in pairs:
        if i not in matched_gt and j not in matched_pred:
            result.append((i, j))
            matched_gt.add(i)
            matched_pred.add(j)
    return result


def match_events(gt: List[Event],
                 pred: List[Event],
                 tolerance_sec: float) -> List[MatchResult]:
    """
    Optimally match GT events to prediction events within ±tolerance_sec.

    Uses the Hungarian algorithm (scipy) for globally optimal assignment,
    or falls back to greedy matching.

    Matching is **instrument-agnostic**: a GT kick can be matched to a
    predicted tom.  The instrument labels are compared *after* matching
    to build the confusion matrix.

    Returns
    -------
    List of MatchResult — one per GT event, one per unmatched prediction.
    """
    if not gt or not pred:
        results = [MatchResult(g, None, None) for g in gt]
        results += [MatchResult(None, p, None) for p in pred]
        return results

    gt_times   = np.array([e.time_sec for e in gt])
    pred_times = np.array([e.time_sec for e in pred])

    # Cost matrix: |Δt| within tolerance, large sentinel otherwise
    INF = 1e9
    cost = np.abs(gt_times[:, None] - pred_times[None, :])
    cost[cost > tolerance_sec] = INF

    if HAS_SCIPY:
        row_idx, col_idx = linear_sum_assignment(cost)
        matched_pairs = [
            (r, c) for r, c in zip(row_idx, col_idx)
            if cost[r, c] < INF
        ]
    else:
        matched_pairs = _greedy_match(gt_times, pred_times, tolerance_sec)

    matched_gt_idx   = {r for r, _ in matched_pairs}
    matched_pred_idx = {c for _, c in matched_pairs}

    results: List[MatchResult] = []

    for r, c in matched_pairs:
        delta_ms = abs(gt[r].time_sec - pred[c].time_sec) * 1000.0
        results.append(MatchResult(gt=gt[r], pred=pred[c], delta_ms=delta_ms))

    for i, g in enumerate(gt):
        if i not in matched_gt_idx:
            results.append(MatchResult(gt=g, pred=None, delta_ms=None))

    for j, p in enumerate(pred):
        if j not in matched_pred_idx:
            results.append(MatchResult(gt=None, pred=p, delta_ms=None))

    return results


# ─── Confusion Matrix ─────────────────────────────────────────────────────────

class ConfusionMatrix:
    """
    Instrument-level confusion matrix.

    Rows  = Ground Truth instrument  (+ FA_LABEL row for false alarms)
    Cols  = Predicted instrument     (+ MISS_LABEL col for misses)

    cell[gt_instrument][pred_instrument] = count of matched pairs
    cell[gt_instrument][MISS_LABEL]      = unmatched GT events (false negatives)
    cell[FA_LABEL][pred_instrument]      = unmatched pred events (false alarms)
    """

    def __init__(self) -> None:
        self._data: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def add(self, result: MatchResult) -> None:
        if result.is_miss:
            self._data[result.gt.instrument][MISS_LABEL] += 1
        elif result.is_false_alarm:
            self._data[FA_LABEL][result.pred.instrument] += 1
        else:
            self._data[result.gt.instrument][result.pred.instrument] += 1

    def get(self, gt_label: str, pred_label: str) -> int:
        return self._data[gt_label][pred_label]

    @property
    def gt_classes(self) -> List[str]:
        """All GT classes that appear in the data (excluding FA_LABEL)."""
        return [k for k in self._data if k != FA_LABEL]

    @property
    def pred_classes(self) -> List[str]:
        """All predicted classes that appear in the data (excluding MISS_LABEL)."""
        pred: set[str] = set()
        for row in self._data.values():
            pred.update(k for k in row if k != MISS_LABEL)
        return sorted(pred)

    def to_numpy(self,
                 row_order: List[str],
                 col_order: List[str],
                 include_miss: bool = True,
                 include_fa:   bool = True,
                 ) -> Tuple[np.ndarray, List[str], List[str]]:
        """
        Export the matrix as a 2-D numpy array.

        Returns (array, row_labels, col_labels).
        """
        rows = row_order[:]
        cols = col_order[:]
        if include_miss:
            cols = cols + [MISS_LABEL]
        if include_fa:
            rows = rows + [FA_LABEL]

        arr = np.zeros((len(rows), len(cols)), dtype=int)
        for ri, r in enumerate(rows):
            for ci, c in enumerate(cols):
                arr[ri, ci] = self._data[r][c]

        return arr, rows, cols

    def to_dict(self) -> Dict:
        return {gt: dict(pred) for gt, pred in self._data.items()}


# ─── Per-instrument metrics ────────────────────────────────────────────────────

@dataclass
class InstrumentMetrics:
    instrument: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def support(self) -> int:
        """Total GT events for this instrument."""
        return self.tp + self.fn

    def to_dict(self) -> Dict:
        return {
            "instrument": self.instrument,
            "precision": round(self.precision, 4),
            "recall":    round(self.recall,    4),
            "f1":        round(self.f1,        4),
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "support": self.support,
        }


def compute_metrics(cm: ConfusionMatrix,
                    instruments: List[str]) -> Dict[str, InstrumentMetrics]:
    """
    Derive per-instrument P / R / F1 from the confusion matrix.

    For instrument X:
      TP = cm[X][X]                          (correct detection)
      FN = sum(cm[X][*]) − TP + cm[X][MISS]  (missed or misclassified away from X)
      FP = sum(cm[*][X]) − TP + cm[FA][X]    (predicted X but was something else,
                                               or predicted X with no GT)
    """
    metrics: Dict[str, InstrumentMetrics] = {}

    for inst in instruments:
        m = InstrumentMetrics(instrument=inst)
        m.tp = cm.get(inst, inst)

        # FN: all GT-X events not correctly detected as X
        for pred_label in cm.pred_classes + [MISS_LABEL]:
            if pred_label != inst:
                m.fn += cm.get(inst, pred_label)

        # FP: all predictions labelled X that aren't TP
        for gt_label in cm.gt_classes + [FA_LABEL]:
            if gt_label != inst:
                m.fp += cm.get(gt_label, inst)

        metrics[inst] = m

    return metrics


# ─── Terminal report ──────────────────────────────────────────────────────────

ANSI = {
    "reset":  "\033[0m",
    "bold":   "\033[1m",
    "green":  "\033[92m",
    "yellow": "\033[93m",
    "red":    "\033[91m",
    "cyan":   "\033[96m",
    "dim":    "\033[2m",
}

def _colour(value: float, use_colour: bool) -> str:
    """Return ANSI colour code for a 0-1 metric value."""
    if not use_colour:
        return ""
    if value >= 0.80:
        return ANSI["green"]
    if value >= 0.50:
        return ANSI["yellow"]
    return ANSI["red"]


def _fmt(value: float, use_colour: bool) -> str:
    c = _colour(value, use_colour)
    r = ANSI["reset"] if use_colour else ""
    return f"{c}{value:.3f}{r}"


def print_metrics_table(metrics: Dict[str, InstrumentMetrics],
                         label_map: Dict[str, str],
                         use_colour: bool = True) -> None:
    col_w = [20, 10, 10, 10, 8, 8, 8, 10]
    header = ["Instrument", "Precision", "Recall", "F1-score",
              "TP", "FP", "FN", "Support"]

    sep = "─" * sum(col_w)
    b = ANSI["bold"] if use_colour else ""
    r = ANSI["reset"] if use_colour else ""
    c = ANSI["cyan"] if use_colour else ""

    print(f"\n{b}{'Per-Instrument Metrics':^{sum(col_w)}}{r}")
    print(sep)
    print(f"{b}{'  '.join(h.ljust(w) for h, w in zip(header, col_w))}{r}")
    print(sep)

    for m in metrics.values():
        label = label_map.get(m.instrument, m.instrument)
        row = [
            label.ljust(col_w[0]),
            _fmt(m.precision, use_colour).ljust(col_w[1] + (len(_colour(m.precision, use_colour)) + len(ANSI["reset"])) if use_colour else 0),
            _fmt(m.recall,    use_colour).ljust(col_w[2] + (len(_colour(m.recall, use_colour))    + len(ANSI["reset"])) if use_colour else 0),
            _fmt(m.f1,        use_colour).ljust(col_w[3] + (len(_colour(m.f1, use_colour))        + len(ANSI["reset"])) if use_colour else 0),
            str(m.tp).ljust(col_w[4]),
            str(m.fp).ljust(col_w[5]),
            str(m.fn).ljust(col_w[6]),
            str(m.support).ljust(col_w[7]),
        ]
        print("  ".join(row))

    print(sep)

    # Macro averages (unweighted)
    vals = list(metrics.values())
    macro_p  = float(np.mean([m.precision for m in vals]))
    macro_r  = float(np.mean([m.recall    for m in vals]))
    macro_f1 = float(np.mean([m.f1        for m in vals]))
    tot_tp   = sum(m.tp for m in vals)
    tot_fp   = sum(m.fp for m in vals)
    tot_fn   = sum(m.fn for m in vals)
    tot_sup  = sum(m.support for m in vals)
    row = [
        f"{b}Macro avg{r}".ljust(col_w[0] + len(b) + len(r)),
        _fmt(macro_p,  use_colour).ljust(col_w[1] + (10 if use_colour else 0)),
        _fmt(macro_r,  use_colour).ljust(col_w[2] + (10 if use_colour else 0)),
        _fmt(macro_f1, use_colour).ljust(col_w[3] + (10 if use_colour else 0)),
        str(tot_tp).ljust(col_w[4]),
        str(tot_fp).ljust(col_w[5]),
        str(tot_fn).ljust(col_w[6]),
        str(tot_sup).ljust(col_w[7]),
    ]
    print("  ".join(row))
    print(sep)


def print_confusion_matrix(cm: ConfusionMatrix,
                            row_order: List[str],
                            col_order: List[str],
                            label_map: Dict[str, str],
                            use_colour: bool = True) -> None:
    """
    Print the confusion matrix as a compact ASCII table.

    Rows  = Ground Truth (what the drum actually was)
    Cols  = Prediction   (what the model said it was)
    Miss  = GT events with no prediction within tolerance
    FA    = Predicted events with no matching GT (False Alarm)
    """
    arr, rows, cols = cm.to_numpy(row_order, col_order,
                                   include_miss=True, include_fa=True)

    # Display labels
    col_labels = [label_map.get(c, c) if c not in (MISS_LABEL, FA_LABEL)
                  else ("Miss" if c == MISS_LABEL else "FA")
                  for c in cols]
    row_labels = [label_map.get(r, r) if r not in (MISS_LABEL, FA_LABEL)
                  else ("Miss" if r == MISS_LABEL else "FA")
                  for r in rows]

    cell_w = max(6, max(len(l) for l in col_labels) + 1)
    row_label_w = max(12, max(len(l) for l in row_labels) + 2)

    b = ANSI["bold"] if use_colour else ""
    r = ANSI["reset"] if use_colour else ""
    g = ANSI["green"] if use_colour else ""
    d = ANSI["dim"]   if use_colour else ""

    sep = "─" * (row_label_w + (cell_w + 1) * len(cols))

    print(f"\n{b}{'Confusion Matrix':^{len(sep)}}{r}")
    print(f"{d}  Rows = Ground Truth   │   Cols = Prediction   "
          f"│   Miss = no pred within ±{args_tolerance_ms:.0f} ms   │   FA = spurious prediction{r}\n")
    print(sep)

    # Header row
    header = " " * row_label_w
    for lbl in col_labels:
        header += f"{b}{lbl:^{cell_w}}{r}"
    print(header)
    print(sep)

    # Body
    row_totals = arr.sum(axis=1)
    for ri, (rl, row_total) in enumerate(zip(row_labels, row_totals)):
        line = f"{b}{rl:<{row_label_w}}{r}"
        for ci, val in enumerate(arr[ri]):
            s = str(val) if val > 0 else "·"
            # Highlight the diagonal (correct predictions) in green
            if rows[ri] not in (FA_LABEL,) and cols[ci] == rows[ri]:
                cell = f"{g}{s:^{cell_w}}{r}"
            else:
                cell = f"{s:^{cell_w}}"
            line += cell
        # Row total
        line += f"  {d}Σ={row_total}{r}"
        print(line)

    print(sep)

    # Column totals
    col_totals = arr.sum(axis=0)
    footer = f"{d}{'Σ':<{row_label_w}}{r}"
    for ct in col_totals:
        footer += f"{d}{str(ct):^{cell_w}}{r}"
    print(footer)
    print(sep)


# ─── Matplotlib confusion matrix ──────────────────────────────────────────────

def plot_confusion_matrix(cm: ConfusionMatrix,
                           row_order: List[str],
                           col_order: List[str],
                           label_map: Dict[str, str],
                           output_path: str,
                           tolerance_ms: float) -> None:
    """
    Save a colour-coded confusion matrix heatmap as PNG.

    The matrix is **row-normalised** (each GT class sums to 1.0) so
    colour intensity reflects the *rate* of each confusion type,
    not the raw count — useful when class sizes differ.
    Raw counts are annotated on each cell.
    """
    if not HAS_MPL:
        print("[warn] matplotlib not installed — skipping plot.", file=sys.stderr)
        return

    arr, rows, cols = cm.to_numpy(row_order, col_order,
                                   include_miss=True, include_fa=True)

    col_labels = [label_map.get(c, "Miss" if c == MISS_LABEL else "FA")
                  for c in cols]
    row_labels = [label_map.get(r, "FA" if r == FA_LABEL else r)
                  for r in rows]

    # Row-normalise for colour; keep raw counts for annotation
    row_sums = arr.sum(axis=1, keepdims=True).astype(float)
    row_sums[row_sums == 0] = 1.0
    norm_arr = arr.astype(float) / row_sums

    n_rows, n_cols = arr.shape
    fig_w = max(10, n_cols * 1.1)
    fig_h = max(7,  n_rows * 0.85)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Custom colourmap:
    #   diagonal cells (TP) → green shades
    #   off-diagonal        → red shades
    #   Miss / FA cells     → grey shades
    # We build a single RGBA array manually for full control.
    rgba = np.ones((n_rows, n_cols, 4))  # white by default

    for ri in range(n_rows):
        for ci in range(n_cols):
            v = norm_arr[ri, ci]          # 0..1

            is_miss = cols[ci] == MISS_LABEL
            is_fa   = rows[ri] == FA_LABEL
            is_diag = (rows[ri] == cols[ci] and
                       rows[ri] not in (FA_LABEL,) and
                       cols[ci] not in (MISS_LABEL,))

            if is_diag:
                # Green: correct detection — darker = higher rate
                rgba[ri, ci] = (0.13 + (1 - v) * 0.50,   # R
                                0.55 + v * 0.35,           # G
                                0.13 + (1 - v) * 0.40,    # B
                                1.0)
            elif is_miss or is_fa:
                # Grey: structural miss / false alarm column
                rgba[ri, ci] = (0.75 - v * 0.30,
                                0.75 - v * 0.30,
                                0.75 - v * 0.30,
                                1.0)
            else:
                # Red: confusion between classes — darker = higher rate
                rgba[ri, ci] = (0.85 + v * 0.10,           # R
                                0.15 + (1 - v) * 0.20,     # G
                                0.15 + (1 - v) * 0.20,     # B
                                1.0)

    ax.imshow(rgba, aspect="auto", interpolation="nearest")

    # Annotate cells with raw count (and normalised % for non-zero)
    for ri in range(n_rows):
        for ci in range(n_cols):
            count = arr[ri, ci]
            pct   = norm_arr[ri, ci] * 100
            if count == 0:
                txt = "·"
                colour = "#aaaaaa"
            elif count < 10:
                txt = str(count)
                colour = "white"
            else:
                txt = f"{count}\n({pct:.0f}%)"
                colour = "white"
            ax.text(ci, ri, txt, ha="center", va="center",
                    fontsize=9, color=colour, fontweight="bold")

    # Axes
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, rotation=40, ha="right", fontsize=10)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=10)

    ax.set_xlabel("Predicted  →", fontsize=11, labelpad=10)
    ax.set_ylabel("Ground Truth  →", fontsize=11, labelpad=10)

    # Draw a faint grid
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="#cccccc", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Separate the FA row and Miss col visually with a thicker line
    if FA_LABEL in rows:
        fa_ri = rows.index(FA_LABEL)
        ax.axhline(fa_ri - 0.5, color="#555555", linewidth=1.5)
    if MISS_LABEL in cols:
        miss_ci = cols.index(MISS_LABEL)
        ax.axvline(miss_ci - 0.5, color="#555555", linewidth=1.5)

    ax.set_title(
        f"DrumAI Confusion Matrix  (tolerance ±{tolerance_ms:.0f} ms)\n"
        f"Row-normalised — colour intensity shows rate; numbers show raw count",
        fontsize=12, pad=14,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Confusion matrix saved → {output_path}")


# ─── Timing statistics ────────────────────────────────────────────────────────

def timing_stats(matches: List[MatchResult]) -> Dict:
    """Compute timing error statistics for all matched pairs."""
    deltas = [m.delta_ms for m in matches
              if m.delta_ms is not None]
    if not deltas:
        return {}
    d = np.array(deltas)
    return {
        "n_matched": len(d),
        "mean_error_ms":   round(float(d.mean()), 2),
        "median_error_ms": round(float(np.median(d)), 2),
        "std_error_ms":    round(float(d.std()), 2),
        "max_error_ms":    round(float(d.max()), 2),
        "within_10ms_pct": round(float((d <= 10).mean() * 100), 1),
        "within_20ms_pct": round(float((d <= 20).mean() * 100), 1),
    }


# ─── Summary banner ───────────────────────────────────────────────────────────

def print_summary(gt_path: str, pred_path: str,
                  n_gt: int, n_pred: int,
                  tolerance_ms: float,
                  matches: List[MatchResult],
                  use_colour: bool) -> None:
    b = ANSI["bold"] if use_colour else ""
    r = ANSI["reset"] if use_colour else ""
    c = ANSI["cyan"]  if use_colour else ""

    n_matched   = sum(1 for m in matches if not m.is_miss and not m.is_false_alarm)
    n_miss      = sum(1 for m in matches if m.is_miss)
    n_fa        = sum(1 for m in matches if m.is_false_alarm)

    print(f"\n{b}{'DrumAI Benchmark Evaluation':^60}{r}")
    print("─" * 60)
    print(f"  {c}Ground Truth :{r} {gt_path}  ({n_gt} events)")
    print(f"  {c}Prediction   :{r} {pred_path}  ({n_pred} events)")
    print(f"  {c}Tolerance    :{r} ±{tolerance_ms:.0f} ms")
    print("─" * 60)
    print(f"  Matched pairs   : {n_matched}")
    print(f"  Missed (FN)     : {n_miss}  ({n_miss/n_gt*100:.1f}% of GT)")
    print(f"  False alarms    : {n_fa}   ({n_fa/max(n_pred,1)*100:.1f}% of pred)")

    ts = timing_stats(matches)
    if ts:
        print(f"  Timing error    : mean {ts['mean_error_ms']} ms  "
              f"│  median {ts['median_error_ms']} ms  "
              f"│  max {ts['max_error_ms']} ms")
        print(f"  Within 10 ms    : {ts['within_10ms_pct']}%   "
              f"│  within 20 ms: {ts['within_20ms_pct']}%")
    print("─" * 60)


# ─── JSON report ──────────────────────────────────────────────────────────────

def save_json_report(output_path: str,
                     gt_path: str,
                     pred_path: str,
                     tolerance_ms: float,
                     metrics: Dict[str, InstrumentMetrics],
                     cm: ConfusionMatrix,
                     matches: List[MatchResult]) -> None:
    report = {
        "evaluation": {
            "ground_truth":  gt_path,
            "prediction":    pred_path,
            "tolerance_ms":  tolerance_ms,
        },
        "timing_stats": timing_stats(matches),
        "per_instrument": {k: v.to_dict() for k, v in metrics.items()},
        "macro_avg": {
            "precision": round(float(np.mean([m.precision for m in metrics.values()])), 4),
            "recall":    round(float(np.mean([m.recall    for m in metrics.values()])), 4),
            "f1":        round(float(np.mean([m.f1        for m in metrics.values()])), 4),
        },
        "confusion_matrix": cm.to_dict(),
    }
    Path(output_path).write_text(json.dumps(report, indent=2))
    print(f"[report] JSON report saved → {output_path}")


# ─── CLI ──────────────────────────────────────────────────────────────────────

# Module-level variable so print functions can reference it
args_tolerance_ms: float = 50.0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="benchmark_eval.py",
        description="DrumAI Ground Truth vs. Prediction Evaluator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("ground_truth",  help="Path to Ground Truth DrumScore JSON")
    p.add_argument("prediction",    help="Path to Model Prediction DrumScore JSON")
    p.add_argument(
        "--tolerance", type=float, default=50.0, metavar="MS",
        help="Match window ±MS milliseconds (default: 50)"
    )
    p.add_argument(
        "--instruments", default="kick,snare,hihat_closed,hihat_open",
        metavar="LIST",
        help="Comma-separated instrument keys for P/R/F1 table "
             "(default: kick,snare,hihat_closed,hihat_open)"
    )
    p.add_argument(
        "--group-hihats", action="store_true",
        help="Merge hihat_closed + hihat_open → 'hihat' before evaluation"
    )
    p.add_argument(
        "--min-confidence", type=float, default=0.0, metavar="F",
        help="Discard prediction events below this confidence (0-1, default: 0)"
    )
    p.add_argument(
        "--plot", metavar="PATH",
        help="Save confusion matrix heatmap PNG to PATH"
    )
    p.add_argument(
        "--output", metavar="PATH",
        help="Save full evaluation report as JSON to PATH"
    )
    p.add_argument(
        "--no-color", action="store_true",
        help="Disable ANSI colour in terminal output"
    )
    return p


def main() -> None:
    global args_tolerance_ms

    parser = build_parser()
    args = parser.parse_args()

    args_tolerance_ms = args.tolerance
    tolerance_sec     = args.tolerance / 1000.0
    use_colour        = not args.no_color and sys.stdout.isatty()

    # ── Load ──────────────────────────────────────────────────────────────────
    try:
        gt_events   = load_events(args.ground_truth,  group_hihats=args.group_hihats)
        pred_events = load_events(args.prediction,
                                  min_confidence=args.min_confidence,
                                  group_hihats=args.group_hihats)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(1)

    if not gt_events:
        print("[error] Ground truth file contains no events.", file=sys.stderr)
        sys.exit(1)

    # ── Match ─────────────────────────────────────────────────────────────────
    matches = match_events(gt_events, pred_events, tolerance_sec)

    # ── Build confusion matrix ────────────────────────────────────────────────
    cm = ConfusionMatrix()
    for m in matches:
        cm.add(m)

    # ── Instrument lists ──────────────────────────────────────────────────────
    eval_instruments = args.instruments.split(",")
    if args.group_hihats:
        # Replace hihat_closed / hihat_open with merged "hihat"
        eval_instruments = [
            "hihat" if i in ("hihat_closed", "hihat_open") else i
            for i in eval_instruments
        ]
        eval_instruments = list(dict.fromkeys(eval_instruments))  # dedupe, order-stable

    # Build display order for confusion matrix rows/cols
    # (all GT and pred classes that appear, in canonical order)
    all_classes = sorted(
        set(cm.gt_classes) | set(cm.pred_classes),
        key=lambda x: INSTRUMENT_ORDER.index(x) if x in INSTRUMENT_ORDER else 99
    )

    label_map = {**INSTRUMENT_LABELS,
                 MISS_LABEL: "Miss", FA_LABEL: "FA"}

    # ── Compute metrics ───────────────────────────────────────────────────────
    # Only compute for instruments that are requested AND present in GT
    present_eval = [i for i in eval_instruments if i in cm.gt_classes]
    missing_eval  = [i for i in eval_instruments if i not in cm.gt_classes]
    if missing_eval:
        print(f"[warn] Instruments not found in GT: {missing_eval}", file=sys.stderr)

    metrics = compute_metrics(cm, present_eval)

    # ── Print ─────────────────────────────────────────────────────────────────
    print_summary(args.ground_truth, args.prediction,
                  len(gt_events), len(pred_events),
                  args.tolerance, matches, use_colour)

    print_metrics_table(metrics, label_map, use_colour)
    print_confusion_matrix(cm, all_classes, all_classes,
                            label_map, use_colour)

    # ── Optional outputs ──────────────────────────────────────────────────────
    if args.plot:
        plot_confusion_matrix(cm, all_classes, all_classes,
                               label_map, args.plot, args.tolerance)

    if args.output:
        save_json_report(args.output,
                         args.ground_truth, args.prediction,
                         args.tolerance, metrics, cm, matches)


if __name__ == "__main__":
    main()
