"""Build HuggingFace-ready dataset from transcript.txt and audio files.

Validates audio, computes statistics, splits into train/val/test CSVs.

Usage:
    python scripts/dataset_builder.py --transcript data/transcripts/transcript.txt --audio_dir data/audio
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Tuple

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.audio_utils import get_audio_duration, validate_audio
from utils.dataset_utils import load_transcript_file, train_val_test_split, save_split_csv
from utils.logging_utils import setup_logger

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

logger = setup_logger("dataset_builder", log_dir="logs")


def build_dataset(
    transcript_path: str,
    audio_dir: str,
    output_dir: str,
    use_progress: bool = True,
) -> None:
    """Validate audio, compute statistics, split into train/val/test CSVs.

    Statistics: total samples, total duration hours, average audio length,
    vocabulary size, unique characters. Saved to data/dataset_stats.txt.

    Args:
        transcript_path: Path to transcript.txt (supports pipe or tab format).
        audio_dir: Directory containing WAV files.
        output_dir: Where to save split CSVs and stats.
        use_progress: Whether to show progress bar.
    """
    transcript_path = Path(transcript_path)
    audio_dir = Path(audio_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transcripts = load_transcript_file(str(transcript_path))
    logger.info(f"Loaded {len(transcripts)} transcripts")

    valid_items: List[Tuple[str, str]] = []
    total_duration = 0.0
    durations: List[float] = []
    vocab: set[str] = set()
    invalid_count = 0

    items = list(transcripts.items())
    iterator = tqdm(items, desc="Validating") if (HAS_TQDM and use_progress) else items

    for file_id, text in iterator:
        wav_path = audio_dir / f"{file_id}.wav"
        info = validate_audio(str(wav_path))

        if not info["valid"]:
            logger.debug(f"Invalid audio {file_id}: {info.get('error', 'unknown')}")
            invalid_count += 1
            continue

        dur = info["duration_s"]
        total_duration += dur
        durations.append(dur)
        vocab.update(text)
        valid_items.append((file_id, text))

    logger.info(f"Valid audio files: {len(valid_items)}")
    logger.info(f"Invalid / missing: {invalid_count}")

    if not valid_items:
        logger.error("No valid samples found. Aborting.")
        return

    avg_dur = total_duration / len(durations) if durations else 0.0
    total_hours = total_duration / 3600.0
    all_words = set()
    for _, text in valid_items:
        all_words.update(text.split())
    vocab_size = len(all_words)
    unique_chars = len(vocab)

    stats_lines = [
        "=" * 50,
        "DATASET STATISTICS",
        "=" * 50,
        f"Total samples           : {len(valid_items)}",
        f"Total duration (hours)  : {total_hours:.2f}",
        f"Average audio length    : {avg_dur:.2f} s",
        f"Vocabulary size (words) : {vocab_size}",
        f"Unique characters       : {unique_chars}",
        "=" * 50,
    ]
    for line in stats_lines:
        logger.info(line)

    stats_path = output_dir / "dataset_stats.txt"
    with open(stats_path, "w", encoding="utf-8") as f:
        f.write("\n".join(stats_lines) + "\n")

    train, val, test = train_val_test_split(valid_items, 0.8, 0.1, 0.1)
    logger.info(f"Split sizes -> train: {len(train)}, val: {len(val)}, test: {len(test)}")

    save_split_csv(train, str(output_dir / "train.csv"))
    save_split_csv(val, str(output_dir / "val.csv"))
    save_split_csv(test, str(output_dir / "test.csv"))

    logger.info("Dataset build complete.")


def main():
    parser = argparse.ArgumentParser(description="Build and split ASR dataset")
    parser.add_argument(
        "--transcript",
        default="data/transcripts/transcript.txt",
        help="Path to transcript.txt",
    )
    parser.add_argument(
        "--audio_dir",
        default="data/audio",
        help="Directory with WAV files",
    )
    parser.add_argument(
        "--output_dir",
        default="data",
        help="Output directory for CSVs and stats",
    )
    parser.add_argument(
        "--no_progress",
        action="store_true",
        help="Disable progress bar",
    )
    args = parser.parse_args()

    build_dataset(
        args.transcript,
        args.audio_dir,
        args.output_dir,
        use_progress=not args.no_progress,
    )


if __name__ == "__main__":
    main()
