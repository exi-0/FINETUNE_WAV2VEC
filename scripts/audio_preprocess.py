"""Audio preprocessing: verify format, resample, write to output dir.

Supports multi-dataset: recursively finds all wav folders under data_root,
processes all WAV files to a single output directory.

Usage:
    python scripts/audio_preprocess.py --data_root D:\\Download\\DATA
    python scripts/audio_preprocess.py --data_root D:\\Download\\DATA --output_dir data/audio --target_sr 16000
"""

import argparse
import sys
from pathlib import Path
from typing import List

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.audio_utils import validate_audio, load_audio, save_audio
from utils.logging_utils import setup_logger

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

logger = setup_logger("audio_preprocess", log_dir="logs")


def find_wav_folders(data_root: Path) -> List[Path]:
    """Find all directories named 'wav' under data_root."""
    folders = []
    for wav_dir in data_root.rglob("wav"):
        if wav_dir.is_dir():
            folders.append(wav_dir)
    return sorted(folders)


def preprocess_audio(
    data_root: str,
    output_dir: str,
    target_sr: int = 16000,
    use_progress: bool = True,
) -> None:
    """Find all WAV folders under data_root, validate, resample, save to output_dir.

    Skips files that would overwrite (first occurrence wins). Handles
    duplicate filenames across folders by keeping the first processed.

    Args:
        data_root: Root directory containing dataset folders with wav subdirs.
        output_dir: Output directory for processed WAV files.
        target_sr: Target sample rate in Hz.
        use_progress: Whether to show progress bar.
    """
    data_root = Path(data_root).resolve()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wav_folders = find_wav_folders(data_root)
    if not wav_folders:
        raise FileNotFoundError(f"No wav folders found under {data_root}")

    logger.info(f"Found {len(wav_folders)} wav folders")

    all_wav_files: List[Path] = []
    seen_names: set[str] = set()
    for wav_dir in wav_folders:
        for wav_path in wav_dir.glob("*.wav"):
            if wav_path.name not in seen_names:
                seen_names.add(wav_path.name)
                all_wav_files.append(wav_path)

    logger.info(f"Processing {len(all_wav_files)} unique WAV files")

    iterator = tqdm(all_wav_files, desc="Preprocessing") if (HAS_TQDM and use_progress) else all_wav_files

    processed = 0
    resampled = 0
    errors = 0

    for wav_path in iterator:
        info = validate_audio(str(wav_path))
        if not info["valid"]:
            logger.warning(f"Skipping invalid file {wav_path.name}: {info['error']}")
            errors += 1
            continue

        needs_resample = info["sample_rate"] != target_sr
        needs_mono = info["channels"] != 1

        waveform, sr = load_audio(str(wav_path), target_sr=target_sr)
        if needs_resample or needs_mono:
            resampled += 1

        out_path = output_dir / wav_path.name
        save_audio(str(out_path), waveform, sr)
        processed += 1

    logger.info(
        f"Processed: {processed} | Resampled/converted: {resampled} | Errors: {errors}"
    )


def main():
    parser = argparse.ArgumentParser(description="Preprocess audio for ASR")
    parser.add_argument(
        "--data_root",
        default="D:\\Download\\DATA",
        help="Root directory containing dataset folders with wav subdirs",
    )
    parser.add_argument(
        "--output_dir",
        default="data/audio",
        help="Output directory for processed WAVs",
    )
    parser.add_argument(
        "--target_sr",
        type=int,
        default=16000,
        help="Target sample rate",
    )
    parser.add_argument(
        "--no_progress",
        action="store_true",
        help="Disable progress bar",
    )
    args = parser.parse_args()

    preprocess_audio(
        args.data_root,
        args.output_dir,
        args.target_sr,
        use_progress=not args.no_progress,
    )


if __name__ == "__main__":
    main()
