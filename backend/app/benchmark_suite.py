"""Run benchmark predictions and evaluation across a benchmark dataset."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from . import benchmark_eval as be

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


DEFAULT_EVAL_INSTRUMENTS = ["kick", "snare", "hihat_closed", "hihat_open"]


@dataclass
class BenchmarkItem:
    slug: str
    title: str
    audio_path: Path
    ground_truth_path: Path


def _load_manifest(dataset_dir: Path) -> Dict[str, str]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        return {}

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    mapping: Dict[str, str] = {}
    for item in raw.get("items", []):
        slug = str(item.get("slug", "")).strip()
        title = str(item.get("title", slug)).strip() or slug
        if slug:
            mapping[slug] = title
    return mapping


def _find_audio_file(song_dir: Path) -> Path:
    candidates = sorted(
        path
        for path in song_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    )
    if not candidates:
        raise FileNotFoundError(f"No audio file found in {song_dir}")
    return candidates[0]


def scan_benchmark_dataset(dataset_dir: Path) -> List[BenchmarkItem]:
    titles = _load_manifest(dataset_dir)
    items: List[BenchmarkItem] = []

    for song_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        gt_path = song_dir / "ground_truth.json"
        if not gt_path.exists():
            continue
        audio_path = _find_audio_file(song_dir)
        slug = song_dir.name
        title = titles.get(slug, slug)
        items.append(BenchmarkItem(slug=slug, title=title, audio_path=audio_path, ground_truth_path=gt_path))

    return items


def _transcribe_audio(audio_path: Path, backend: str, stems_dir: Path, checkpoint: str | None, device: str) -> dict:
    from .pipeline.formatter import build_drum_score
    from .pipeline.separator import get_audio_info, separate_drums
    from .pipeline.transcriber import detect_bpm_and_beats, transcribe_drums

    stems_dir.mkdir(parents=True, exist_ok=True)
    drum_path = separate_drums(str(audio_path), str(stems_dir))
    audio_info = get_audio_info(drum_path)

    if backend == "crnn":
        if not checkpoint:
            raise ValueError("CRNN backend requires --checkpoint")
        from .ml.infer import transcribe as transcribe_with_crnn

        bpm, _ = detect_bpm_and_beats(drum_path)
        events = transcribe_with_crnn(
            drum_path,
            bpm=bpm,
            checkpoint_path=checkpoint,
            device=device,
        )
    else:
        events, bpm = transcribe_drums(drum_path)

    return build_drum_score(
        events=events,
        bpm=bpm,
        duration_sec=audio_info["duration_sec"],
        title=audio_path.stem,
        source_file=audio_path.name,
    )


def _metrics_to_dict(metrics: Dict[str, be.InstrumentMetrics]) -> Dict[str, Dict]:
    return {name: metric.to_dict() for name, metric in metrics.items()}


def _evaluate_pair(
    gt_path: Path,
    pred_path: Path,
    tolerance_ms: float,
    eval_instruments: Sequence[str],
    group_hihats: bool,
    min_confidence: float,
) -> Dict:
    tolerance_sec = tolerance_ms / 1000.0
    gt_events = be.load_events(str(gt_path), group_hihats=group_hihats)
    pred_events = be.load_events(str(pred_path), min_confidence=min_confidence, group_hihats=group_hihats)
    matches = be.match_events(gt_events, pred_events, tolerance_sec)

    cm = be.ConfusionMatrix()
    for match in matches:
        cm.add(match)

    present_eval = [inst for inst in eval_instruments if inst in cm.gt_classes]
    metrics = be.compute_metrics(cm, present_eval)

    return {
        "ground_truth_events": len(gt_events),
        "prediction_events": len(pred_events),
        "matches": matches,
        "confusion_matrix": cm,
        "metrics": metrics,
        "timing_stats": be.timing_stats(matches),
        "macro_avg": {
            "precision": round(sum(m.precision for m in metrics.values()) / max(len(metrics), 1), 4),
            "recall": round(sum(m.recall for m in metrics.values()) / max(len(metrics), 1), 4),
            "f1": round(sum(m.f1 for m in metrics.values()) / max(len(metrics), 1), 4),
        },
    }


def _write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_suite(
    dataset_dir: Path,
    output_dir: Path,
    backend: str,
    tolerance_ms: float,
    eval_instruments: Sequence[str],
    group_hihats: bool,
    min_confidence: float,
    checkpoint: str | None,
    device: str,
    overwrite_predictions: bool,
    dry_run: bool,
) -> Dict:
    items = scan_benchmark_dataset(dataset_dir)
    predictions_dir = output_dir / "predictions"
    reports_dir = output_dir / "reports"
    stems_root = output_dir / "stems"
    plots_dir = output_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        return {
            "dataset_dir": str(dataset_dir),
            "output_dir": str(output_dir),
            "backend": backend,
            "song_count": len(items),
            "songs": [{"slug": item.slug, "title": item.title, "audio": str(item.audio_path)} for item in items],
        }

    aggregate_cm = be.ConfusionMatrix()
    song_summaries: List[Dict] = []

    # Pre-convert eval_instruments so per-song reports use the same instrument
    # names as the loaded events.  When --group-hihats is set, load_events()
    # renames hihat_closed/hihat_open → "hihat" *before* building the confusion
    # matrix, so checking for "hihat_closed" in cm.gt_classes will always fail
    # and hihat would be silently dropped from every per-song report.
    per_song_eval_instruments = list(eval_instruments)
    if group_hihats:
        per_song_eval_instruments = [
            "hihat" if inst in {"hihat_closed", "hihat_open"} else inst
            for inst in per_song_eval_instruments
        ]
        per_song_eval_instruments = list(dict.fromkeys(per_song_eval_instruments))

    for index, item in enumerate(items, start=1):
        print(f"[{index}/{len(items)}] {item.slug} :: {item.title}")
        pred_path = predictions_dir / f"{item.slug}.json"
        report_path = reports_dir / f"{item.slug}.json"

        if overwrite_predictions or not pred_path.exists():
            prediction = _transcribe_audio(
                item.audio_path,
                backend=backend,
                stems_dir=stems_root / item.slug,
                checkpoint=checkpoint,
                device=device,
            )
            _write_json(pred_path, prediction)
        else:
            print(f"  reusing prediction -> {pred_path}")

        evaluation = _evaluate_pair(
            item.ground_truth_path,
            pred_path,
            tolerance_ms=tolerance_ms,
            eval_instruments=per_song_eval_instruments,
            group_hihats=group_hihats,
            min_confidence=min_confidence,
        )

        for match in evaluation["matches"]:
            aggregate_cm.add(match)

        song_report = {
            "slug": item.slug,
            "title": item.title,
            "ground_truth": str(item.ground_truth_path),
            "prediction": str(pred_path),
            "ground_truth_events": evaluation["ground_truth_events"],
            "prediction_events": evaluation["prediction_events"],
            "macro_avg": evaluation["macro_avg"],
            "timing_stats": evaluation["timing_stats"],
            "per_instrument": _metrics_to_dict(evaluation["metrics"]),
            "confusion_matrix": evaluation["confusion_matrix"].to_dict(),
        }
        _write_json(report_path, song_report)

        song_summaries.append(
            {
                "slug": item.slug,
                "title": item.title,
                "ground_truth_events": evaluation["ground_truth_events"],
                "prediction_events": evaluation["prediction_events"],
                "macro_f1": evaluation["macro_avg"]["f1"],
                "report_path": str(report_path),
                "prediction_path": str(pred_path),
            }
        )

    eval_instruments = list(eval_instruments)
    if group_hihats:
        eval_instruments = ["hihat" if inst in {"hihat_closed", "hihat_open"} else inst for inst in eval_instruments]
        eval_instruments = list(dict.fromkeys(eval_instruments))

    present_eval = [inst for inst in eval_instruments if inst in aggregate_cm.gt_classes]
    aggregate_metrics = be.compute_metrics(aggregate_cm, present_eval)
    aggregate_report = {
        "backend": backend,
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "song_count": len(song_summaries),
        "tolerance_ms": tolerance_ms,
        "group_hihats": group_hihats,
        "per_instrument": _metrics_to_dict(aggregate_metrics),
        "macro_avg": {
            "precision": round(sum(m.precision for m in aggregate_metrics.values()) / max(len(aggregate_metrics), 1), 4),
            "recall": round(sum(m.recall for m in aggregate_metrics.values()) / max(len(aggregate_metrics), 1), 4),
            "f1": round(sum(m.f1 for m in aggregate_metrics.values()) / max(len(aggregate_metrics), 1), 4),
        },
        "confusion_matrix": aggregate_cm.to_dict(),
        "songs": song_summaries,
    }
    _write_json(output_dir / "summary.json", aggregate_report)

    all_classes = sorted(
        set(aggregate_cm.gt_classes) | set(aggregate_cm.pred_classes),
        key=lambda name: be.INSTRUMENT_ORDER.index(name) if name in be.INSTRUMENT_ORDER else 99,
    )
    be.plot_confusion_matrix(
        aggregate_cm,
        all_classes,
        all_classes,
        {**be.INSTRUMENT_LABELS, be.MISS_LABEL: "Miss", be.FA_LABEL: "FA"},
        str(plots_dir / "aggregate_confusion_matrix.png"),
        tolerance_ms,
    )
    return aggregate_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Drum AI benchmark predictions and evaluation")
    parser.add_argument("dataset_dir", help="Path to benchmark_dataset")
    parser.add_argument(
        "--output-dir",
        help="Output directory (default: <dataset_dir>/benchmark_results/<backend>)",
    )
    parser.add_argument("--backend", choices=["rule", "crnn"], default="rule")
    parser.add_argument("--checkpoint", help="CRNN checkpoint path when backend=crnn")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    parser.add_argument("--tolerance", type=float, default=50.0, help="Match tolerance in milliseconds")
    parser.add_argument(
        "--instruments",
        default="kick,snare,hihat_closed,hihat_open",
        help="Comma-separated instruments for the main metric table",
    )
    parser.add_argument("--group-hihats", action="store_true", help="Merge closed/open hi-hats into a single class")
    parser.add_argument("--min-confidence", type=float, default=0.0, help="Minimum prediction confidence")
    parser.add_argument("--overwrite-predictions", action="store_true", help="Re-run transcription even if prediction JSON exists")
    parser.add_argument("--dry-run", action="store_true", help="Only scan the dataset and print the run plan")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir) if args.output_dir else dataset_dir / "benchmark_results" / args.backend
    report = run_suite(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        backend=args.backend,
        tolerance_ms=args.tolerance,
        eval_instruments=[item.strip() for item in args.instruments.split(",") if item.strip()],
        group_hihats=args.group_hihats,
        min_confidence=args.min_confidence,
        checkpoint=args.checkpoint,
        device=args.device,
        overwrite_predictions=args.overwrite_predictions,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"Benchmark complete -> {output_dir}")
        print(json.dumps(report["macro_avg"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
