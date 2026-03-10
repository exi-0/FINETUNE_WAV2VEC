"""Parse SYSPIN Maithili JSON transcripts and produce transcript.txt.

Supports multi-dataset: recursively finds wav folders and *_Transcripts.json
under a data root, combines all into one transcript.txt.

Usage:
    python scripts/parse_json.py --data_root D:\\Download\\DATA
    python scripts/parse_json.py --data_root D:\\Download\\DATA --output_dir data/transcripts
"""

import argparse
import json
import re
import unicodedata
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.logging_utils import setup_logger

logger = setup_logger("parse_json", log_dir="logs")


def normalize_devanagari_spacing(text: str) -> str:
    """Normalize Devanagari text: NFC, collapse multiple spaces, trim.

    Does NOT normalize/remove punctuation per user requirement.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def find_dataset_pairs(data_root: Path) -> List[Tuple[Path, Path]]:
    """Recursively find (wav_folder, json_path) pairs under data_root."""
    pairs: List[Tuple[Path, Path]] = []
    data_root = Path(data_root).resolve()

    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    for json_path in data_root.rglob("*_Transcripts.json"):
        json_dir = json_path.parent
        wav_dir = json_dir / "wav"
        if wav_dir.exists() and wav_dir.is_dir():
            pairs.append((wav_dir, json_path))
            logger.info(f"Found pair: {json_path.name} <-> wav/")
        else:
            logger.warning(f"No wav folder beside {json_path}")

    return pairs


def parse_single_json(
    json_path: Path,
    wav_dir: Path,
    output_lines: Dict[str, str],
) -> Tuple[int, int]:
    """Parse one JSON, add entries to output_lines. Skip missing audio."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    transcripts = data.get("Transcripts", {})
    available_wavs = {p.stem for p in wav_dir.glob("*.wav")}
    matched = 0
    skipped = 0

    for file_id, entry in transcripts.items():
        text = entry.get("Transcript", "").strip()
        if not text:
            skipped += 1
            continue
        if file_id not in available_wavs:
            logger.debug(f"Missing audio for {file_id}, skipping")
            skipped += 1
            continue
        text = normalize_devanagari_spacing(text)
        output_lines[file_id] = text
        matched += 1

    return matched, skipped


def run_multi_dataset(data_root: str, output_dir: str, audio_output_prefix: str = "data/audio") -> Path:
    """Parse all datasets under data_root and write combined transcript.txt.

    Output format: audio_path|text
    Example: data/audio/IISc_SYSPINProject_mai_m_FOOD_00530.wav|क्एंट्री पिता...

    Args:
        data_root: Root directory (e.g. D:\\Download\\DATA).
        output_dir: Where to save transcript.txt.
        audio_output_prefix: Prefix for audio paths in output (e.g. data/audio).

    Returns:
        Path to transcript.txt.
    """
    data_root = Path(data_root).resolve()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_dataset_pairs(data_root)
    if not pairs:
        raise FileNotFoundError(
            f"No (wav, *_Transcripts.json) pairs found under {data_root}"
        )

    all_entries: Dict[str, str] = {}
    total_matched = 0
    total_skipped = 0

    for wav_dir, json_path in pairs:
        m, s = parse_single_json(json_path, wav_dir, all_entries)
        total_matched += m
        total_skipped += s

    total_matched = len(all_entries)

    output_path = output_dir / "transcript.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        for file_id, text in sorted(all_entries.items()):
            audio_path = f"{audio_output_prefix}/{file_id}.wav"
            f.write(f"{audio_path}|{text}\n")

    logger.info(f"Total pairs found: {len(pairs)}")
    logger.info(f"Total matched entries: {total_matched}")
    logger.info(f"Transcript saved to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Parse SYSPIN JSON transcripts (multi-dataset support)"
    )
    parser.add_argument(
        "--data_root",
        default="D:\\Download\\DATA",
        help="Root directory containing dataset folders (wav + *_Transcripts.json)",
    )
    parser.add_argument(
        "--output_dir",
        default="data/transcripts",
        help="Output directory for transcript.txt",
    )
    parser.add_argument(
        "--audio_prefix",
        default="data/audio",
        help="Prefix for audio paths in transcript (default: data/audio)",
    )
    args = parser.parse_args()

    run_multi_dataset(args.data_root, args.output_dir, args.audio_prefix)


if __name__ == "__main__":
    main()
