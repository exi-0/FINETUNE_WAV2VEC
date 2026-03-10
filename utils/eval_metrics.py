"""ASR evaluation metrics using jiwer.

Computes WER, CER, MER, WIL, WIP and returns formatted table output.
"""

from typing import Dict, List, Optional

import jiwer


def compute_asr_metrics(
    references: List[str],
    hypotheses: List[str],
) -> Dict[str, float]:
    """Compute WER, CER, MER, WIL, WIP using jiwer.

    Args:
        references: Ground truth transcriptions.
        hypotheses: Model predictions.

    Returns:
        Dict with keys: wer, cer, mer, wil, wip.
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(hypotheses)} hypotheses"
        )
    if not references:
        return {"wer": 0.0, "cer": 0.0, "mer": 0.0, "wil": 0.0, "wip": 0.0}

    wer = jiwer.wer(references, hypotheses)
    cer = jiwer.cer(references, hypotheses)
    mer = jiwer.mer(references, hypotheses)
    wil = jiwer.wil(references, hypotheses)
    wip = jiwer.wip(references, hypotheses)

    return {"wer": wer, "cer": cer, "mer": mer, "wil": wil, "wip": wip}


def metrics_to_table(metrics: Dict[str, float]) -> str:
    """Format metrics as markdown table."""
    lines = [
        "| Metric | Score |",
        "| ------ | ----- |",
    ]
    for name, value in metrics.items():
        lines.append(f"| {name.upper():<4} | {value:.4f} |")
    return "\n".join(lines)


def metrics_to_comparison_table(
    baseline: Dict[str, float],
    final: Dict[str, float],
) -> str:
    """Format before/after comparison as markdown table."""
    lines = [
        "| Metric | Before | After |",
        "| ------ | ------ | ----- |",
    ]
    for key in ("wer", "cer", "mer", "wil", "wip"):
        b = baseline.get(key, 0.0)
        f = final.get(key, 0.0)
        lines.append(f"| {key.upper():<4} | {b:.4f} | {f:.4f} |")
    return "\n".join(lines)
