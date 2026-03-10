"""Run the full ASR pipeline: parse → preprocess → build → train.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --data_root D:\\Download\\DATA --config training/config.yaml
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yaml
from utils.logging_utils import setup_logger

logger = setup_logger("run_pipeline", log_dir="logs")


def run_cmd(cmd: list, cwd: Path) -> int:
    """Run command and return exit code."""
    logger.info(f"Running: {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode != 0:
        logger.error(f"Command failed with code {r.returncode}")
    return r.returncode


def main():
    parser = argparse.ArgumentParser(description="Run full ASR pipeline")
    parser.add_argument("--data_root", default=None, help="Data root (overrides config)")
    parser.add_argument("--config", default="training/config.yaml", help="Config path")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data_root = args.data_root

    config_path = root / args.config if not Path(args.config).is_absolute() else Path(args.config)
    if not data_root and config_path.exists():
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        data_root = cfg.get("paths", {}).get("data_root", "D:\\Download\\DATA")

    data_root = data_root or "D:\\Download\\DATA"

    steps = [
        (["python", "scripts/parse_json.py", "--data_root", data_root], "Parse JSON"),
        (["python", "scripts/audio_preprocess.py", "--data_root", data_root], "Preprocess audio"),
        (["python", "scripts/dataset_builder.py"], "Build dataset"),
        (["python", "training/train_lora.py", "--config", str(config_path)], "Train LoRA"),
    ]

    for cmd, name in steps:
        logger.info(f"=== {name} ===")
        if run_cmd(cmd, root) != 0:
            sys.exit(1)

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
