"""Batch-convert score files to DrumScore JSON, preferring MIDI over MuseScore."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from app.midi_to_json import convert_midi
from app.musescore_to_json import convert_musescore

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


PREFERRED_SUFFIXES = [".mid", ".midi", ".mscz", ".mscx"]
REPEATED_SUFFIX_MARKERS = ["-鼓組", "_鼓組", " 鼓組"]


def _choose_best_source(paths: List[Path]) -> Path:
    ranked = sorted(
        paths,
        key=lambda path: (PREFERRED_SUFFIXES.index(path.suffix.lower()), str(path).lower()),
    )
    return ranked[0]


def _normalise_group_key(path: Path) -> str:
    stem = path.stem.strip().lower()
    for marker in REPEATED_SUFFIX_MARKERS:
        lowered = marker.lower()
        while stem.endswith(lowered + lowered):
            stem = stem[: -len(lowered)]
    return str(path.with_name(stem).with_suffix("")).lower()


def _group_candidates(root: Path) -> Dict[str, List[Path]]:
    grouped: Dict[str, List[Path]] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in PREFERRED_SUFFIXES:
            continue
        key = _normalise_group_key(path)
        grouped.setdefault(key, []).append(path)
    return grouped


def _convert_one(path: Path) -> Dict:
    suffix = path.suffix.lower()
    if suffix in {".mid", ".midi"}:
        return convert_midi(path)
    if suffix in {".mscz", ".mscx"}:
        return convert_musescore(path)
    raise ValueError(f"Unsupported score file: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch convert drum score files to JSON")
    parser.add_argument("input_dir", help="Folder containing .mid/.mscz score files")
    parser.add_argument(
        "--output-dir",
        help="Destination folder for JSON files (default: <input_dir>/ground_truth_json)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .json files in the output folder",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir / "ground_truth_json"
    output_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0
    grouped = _group_candidates(input_dir)

    for group_paths in grouped.values():
        source = _choose_best_source(group_paths)
        output_path = output_dir / f"{source.stem}.json"
        if output_path.exists() and not args.overwrite:
            skipped += 1
            continue

        payload = _convert_one(source)
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        converted += 1
        print(f"[ok] {source.name} -> {output_path.name}")

    print(f"Converted {converted} score(s); skipped {skipped}; output -> {output_dir}")


if __name__ == "__main__":
    main()
