"""Compute ASR metrics (WER, CER, MER, WIL, WIP) from predictions CSV.

Usage:
    python scripts/evaluate.py --references data/test.csv --predictions predictions.csv
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.eval_metrics import compute_asr_metrics, metrics_to_table
from utils.logging_utils import setup_logger

logger = setup_logger("evaluate", log_dir="logs")


def load_csv_with_transcriptions(path: str, file_id_col: str = "file_id", text_col: str = "transcription"):
    """Load CSV and return (file_ids, transcriptions). Assumes file_id, transcription columns."""
    file_ids = []
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if text_col not in cols:
            text_col = cols[1] if len(cols) > 1 else "transcription"
        if file_id_col not in cols:
            file_id_col = cols[0] if cols else "file_id"
        for row in reader:
            file_ids.append(row.get(file_id_col, ""))
            texts.append(row.get(text_col, ""))
    return file_ids, texts


def main():
    parser = argparse.ArgumentParser(description="Compute ASR metrics from references and predictions")
    parser.add_argument("--references", required=True, help="CSV with file_id, transcription (ground truth)")
    parser.add_argument("--predictions", required=True, help="CSV with file_id, transcription (predictions)")
    parser.add_argument("--output", "-o", help="Output file for table")
    args = parser.parse_args()

    _, refs = load_csv_with_transcriptions(args.references)
    pred_ids, hyps = load_csv_with_transcriptions(args.predictions)

    if len(refs) != len(hyps):
        logger.warning(f"Length mismatch: {len(refs)} refs vs {len(hyps)} hyps. Aligning by row index.")

    n = min(len(refs), len(hyps))
    refs = refs[:n]
    hyps = hyps[:n]

    metrics = compute_asr_metrics(refs, hyps)
    table = metrics_to_table(metrics)

    logger.info(f"Metrics:\n{table}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(table + "\n")
        logger.info(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
