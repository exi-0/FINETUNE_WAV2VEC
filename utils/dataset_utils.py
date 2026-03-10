"""Dataset utility functions for splitting, loading, and validating datasets."""

import csv
import random
from pathlib import Path
from typing import Dict, List, Tuple


def load_transcript_file(
    transcript_path: str,
    separator: str = "auto",
) -> Dict[str, str]:
    """Load a transcript.txt file into a dict mapping file_id to transcriptions.

    Supported formats:
      - Tab: file_id<TAB>transcription
      - Pipe: audio_path|transcription (file_id extracted from path stem)

    Returns:
        Dict mapping file ID (no extension) to transcript text.
    """
    transcripts: Dict[str, str] = {}
    path = Path(transcript_path)
    if not path.exists():
        raise FileNotFoundError(f"Transcript file not found: {transcript_path}")

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            if separator == "auto":
                if "|" in line:
                    parts = line.split("|", 1)
                else:
                    parts = line.split("\t", 1)
            else:
                parts = line.split(separator, 1)
            if len(parts) != 2:
                continue
            key, text = parts
            key = key.strip()
            text = text.strip()
            if "|" in key or "/" in key or "\\" in key:
                file_id = Path(key).stem
            else:
                file_id = key
            transcripts[file_id] = text

    return transcripts


def train_val_test_split(
    items: List,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List, List, List]:
    """Split a list into train / validation / test subsets.

    Args:
        items: List of items to split.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for testing.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train, val, test) lists.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, (
        "Ratios must sum to 1.0"
    )

    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]

    return train, val, test


def save_split_csv(
    rows: List[Tuple[str, str]],
    output_path: str,
    header: Tuple[str, str] = ("file_id", "transcription"),
) -> None:
    """Save a dataset split as a CSV file.

    Args:
        rows: List of (file_id, transcription) tuples.
        output_path: Path to the output CSV.
        header: Column names.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
