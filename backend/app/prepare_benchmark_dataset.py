"""Prepare a benchmark dataset from the user's score/audio folder."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


DATASET_SPECS = [
    {"slug": "001_2084", "title": "2084", "audio": "Dear Jane - 2084 (Official Music Video).mp3", "json": "2084 mscz.json"},
    {"slug": "002_ahoy", "title": "Ahoy!! 我ら宝鐘海賊団☆", "audio": "Ahoy!! 我ら宝鐘海賊団.mp3", "json": "Ahoy!! 我ら宝鐘海賊団☆.json"},
    {"slug": "003_aizo", "title": "AIZO", "audio": "AIZO.mp3", "json": "AIZO.json"},
    {"slug": "004_black_shout", "title": "BLACK SHOUT", "audio": "BLACK SHOUT.mp3", "json": "black_shout.json"},
    {"slug": "005_dont_say_lazy", "title": "Don't say lazy", "audio": "Don't say lazy.mp3", "json": "Dont Say Lazy-鼓組-鼓組.json"},
    {"slug": "006_fire_bird", "title": "FIRE BIRD", "audio": "FIRE BIRD.mp3", "json": "fire_bird_full.json"},
    {"slug": "007_girls_legend_u", "title": "GIRLS' LEGEND U", "audio": "GIRLS' LEGEND U.mp3", "json": "GIRL'S_LEGEND_U.json"},
    {"slug": "008_lettersong", "title": "Lettersong", "audio": "Lettersong.mp3", "json": "Lettersong.json"},
    {"slug": "009_los_los_los", "title": "Los! Los! Los!", "audio": "Los! Los! Los!.mp3", "json": "Los!_Los!_Los!.json"},
    {"slug": "010_guitar_lonely_blue_planet", "title": "ギターと孤独と蒼い惑星", "audio": "Lyric Video結束バンドギターと孤独と蒼い惑星 TVアニメぼっちざろっく第5話劇中曲.mp3", "json": "ギターと孤独と蒼い惑星 long v2.json"},
    {"slug": "011_masquerade_rhapsody_reuest", "title": "Masuerade Rhapsody Reuest", "audio": "Masuerade Rhapsody Reuest.mp3", "json": "Masuerade Rhapsody Reuest.json"},
    {"slug": "012_reflect", "title": "REFLECT - Gawr Gura", "audio": "REFLECT - Gawr Gura.mp3", "json": "REFLECT_-_Gawr_Gura.json"},
    {"slug": "013_u_and_i", "title": "U & I", "audio": "U & I.mp3", "json": "U&I.json"},
    {"slug": "014_koyoi_tsuki_no_yakata_nite", "title": "今宵月の館にて", "audio": "Valkyrie今宵月の館にて  戌亥とこ  星街すいせい(Cover).mp3", "json": "今宵月の館にて.json"},
    {"slug": "015_vampire_cover", "title": "ヴァンパイア - 尾丸ポルカ(cover)", "audio": "ヴァンパイア - 尾丸ポルカ(cover).mp3", "json": "ヴァンパイア_-_尾丸ポルカ(cover).json"},
    {"slug": "016_usseewa", "title": "うっせぇわ", "audio": "Adoうっせぇわ .mp3", "json": "うっせぇわ.json"},
    {"slug": "017_umapyoi_densetsu", "title": "うまぴょい伝説", "audio": "うまぴょい伝説.mp3", "json": "うまぴょい伝説.json"},
    {"slug": "018_everblue", "title": "エヴァーブルー", "audio": "エヴァーブルー .mp3", "json": "エヴァーブルー_-_Omaru_Polka.json"},
    {"slug": "019_goodbye_sengen", "title": "グッバイ宣言", "audio": "グッバイ宣言.mp3", "json": "グッバイ宣言.json"},
    {"slug": "020_fansa", "title": "ファンサ", "audio": "ファンサ.mp3", "json": "ファンサ.json"},
    {"slug": "021_fuwafuwa_time", "title": "ふわふわ時間", "audio": "ふわふわ時間.mp3", "json": "ふわふわ時間.json"},
    {"slug": "022_tada_kimi_ni_hare", "title": "ただ君に晴れ", "audio": "ヨルシカ - ただ君に晴れ (MUSIC VIDEO).mp3", "json": "ただ君に晴れ.json"},
    {"slug": "023_tenshi_ni_fureta_yo", "title": "天使にふれたよ！", "audio": "天使にふれたよ!.mp3", "json": "天使にふれたよ！.json"},
    {"slug": "024_seishun_complex", "title": "青春コンプレックス", "audio": "青春コンプレックス.mp3", "json": "青春コンプレックス.json"},
    {"slug": "025_seiza_ni_naretara", "title": "星座になれたら", "audio": "星座になれたら.mp3", "json": "星座になれたら.json"},
    {"slug": "026_natsugasumi", "title": "夏霞", "audio": "夏霞.mp3", "json": "夏霞.json"},
    {"slug": "027_tabibito_no_uta", "title": "旅人の唄", "audio": "旅人の唄 .mp3", "json": "旅人の唄.json"},
    {"slug": "028_hokoritakai_idol", "title": "誇り高きアイドル", "audio": "誇り高きアイドルHoneyWorks feat.Kotoha.mp3", "json": "誇り高きアイドル.json"},
    {"slug": "029_yujian_shen", "title": "遇見神", "audio": "遇見神.mp3", "json": "遇見神.json"},
    {"slug": "030_boku_no_sensou", "title": "僕の戦争", "audio": "僕の戦争.mp3", "json": "僕の戦争.json"},
]


def _link_or_copy(src: Path, dst: Path) -> str:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _write_readme(output_dir: Path, item_count: int) -> None:
    readme = f"""# Benchmark Dataset

This folder is prepared for Drum AI benchmark / CRNN experiments.

Layout:
- one subfolder per song
- `audio.mp3` contains the source audio
- `ground_truth.json` contains the aligned drum events

Prepared songs: {item_count}
Manifest file: `manifest.json`
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def prepare_dataset(source_dir: Path, output_dir: Path, overwrite: bool = False) -> Dict:
    ground_truth_dir = source_dir / "ground_truth_json"
    if not ground_truth_dir.exists():
        raise FileNotFoundError(f"Ground truth folder not found: {ground_truth_dir}")

    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_items: List[Dict] = []

    for spec in DATASET_SPECS:
        audio_src = source_dir / spec["audio"]
        json_src = ground_truth_dir / spec["json"]
        if not audio_src.exists():
            raise FileNotFoundError(f"Missing audio file: {audio_src}")
        if not json_src.exists():
            raise FileNotFoundError(f"Missing JSON file: {json_src}")

        song_dir = output_dir / spec["slug"]
        song_dir.mkdir(parents=True, exist_ok=True)

        audio_dst = song_dir / "audio.mp3"
        json_dst = song_dir / "ground_truth.json"
        link_mode = _link_or_copy(audio_src, audio_dst)
        _link_or_copy(json_src, json_dst)

        manifest_items.append(
            {
                "slug": spec["slug"],
                "title": spec["title"],
                "audio_file": str(audio_dst),
                "ground_truth_file": str(json_dst),
                "source_audio": str(audio_src),
                "source_ground_truth": str(json_src),
                "storage_mode": link_mode,
            }
        )

    manifest = {
        "dataset_name": "drum_ai_benchmark_dataset",
        "source_root": str(source_dir),
        "item_count": len(manifest_items),
        "items": manifest_items,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_readme(output_dir, len(manifest_items))
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare benchmark dataset folders from source assets")
    parser.add_argument("source_dir", help="Folder containing audio files and ground_truth_json/")
    parser.add_argument(
        "--output-dir",
        help="Destination folder (default: <source_dir>/benchmark_dataset)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the existing output directory before recreating it",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir) if args.output_dir else source_dir / "benchmark_dataset"
    manifest = prepare_dataset(source_dir, output_dir, overwrite=args.overwrite)
    print(f"Prepared {manifest['item_count']} songs -> {output_dir}")


if __name__ == "__main__":
    main()
