"""End-to-end LoRA / QLoRA fine-tuning of Wav2Vec2 for Maithili ASR.

Usage:
    python training/train_lora.py --config training/config.yaml
"""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import evaluate
import numpy as np
import torch
import torchaudio
import yaml
from torch.utils.data import Dataset
from transformers import (
    Trainer,
    TrainingArguments,
    Wav2Vec2Processor,
    EarlyStoppingCallback,
)

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.model_loader import load_model_and_processor
from utils.logging_utils import setup_logger

logger = setup_logger("train_lora", log_dir="logs")


# ------------------------------------------------------------------ #
#  Dataset
# ------------------------------------------------------------------ #

class ASRDataset(Dataset):
    """PyTorch dataset for CTC-based ASR training."""

    def __init__(
        self,
        csv_path: str,
        audio_dir: str,
        processor: Wav2Vec2Processor,
        max_duration_s: float = 20.0,
        min_duration_s: float = 0.5,
        sample_rate: int = 16000,
    ):
        self.processor = processor
        self.audio_dir = Path(audio_dir)
        self.sample_rate = sample_rate
        self.max_frames = int(max_duration_s * sample_rate)
        self.min_frames = int(min_duration_s * sample_rate)

        self.samples: List[Dict[str, str]] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append(row)

        logger.info(f"Loaded {len(self.samples)} samples from {csv_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        file_id = sample["file_id"]
        text = sample["transcription"]

        wav_path = self.audio_dir / f"{file_id}.wav"
        waveform, sr = torchaudio.load(str(wav_path))

        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        waveform = waveform.squeeze(0)

        # Duration filter
        if waveform.shape[0] > self.max_frames:
            waveform = waveform[: self.max_frames]

        # Feature extraction
        inputs = self.processor(
            waveform.numpy(),
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding=False,
        )
        input_values = inputs.input_values.squeeze(0)

        # Tokenize labels
        labels = self.processor.tokenizer(
            text, return_tensors="pt"
        ).input_ids.squeeze(0)

        return {
            "input_values": input_values,
            "labels": labels,
        }


# ------------------------------------------------------------------ #
#  Data collator
# ------------------------------------------------------------------ #

@dataclass
class DataCollatorCTCWithPadding:
    """Collate examples with dynamic padding for CTC training."""

    processor: Wav2Vec2Processor
    padding: Union[bool, str] = "longest"

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_values = [f["input_values"] for f in features]
        labels = [f["labels"] for f in features]

        # Pad input values using the feature extractor directly
        batch = self.processor.feature_extractor.pad(
            [{"input_values": iv} for iv in input_values],
            padding=self.padding,
            return_tensors="pt",
        )

        # Pad labels (use -100 so CTC loss ignores padding)
        max_label_len = max(len(l) for l in labels)
        padded_labels = []
        for l in labels:
            pad_len = max_label_len - len(l)
            padded = torch.nn.functional.pad(l, (0, pad_len), value=-100)
            padded_labels.append(padded)

        batch["labels"] = torch.stack(padded_labels)

        # Only return keys the model expects
        return {
            "input_values": batch["input_values"],
            "attention_mask": batch.get("attention_mask"),
            "labels": batch["labels"],
        }


# ------------------------------------------------------------------ #
#  Metrics
# ------------------------------------------------------------------ #

def compute_metrics_factory(processor: Wav2Vec2Processor):
    """Return a compute_metrics function for the HF Trainer."""
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred) -> Dict[str, float]:
        logits = pred.predictions
        pred_ids = np.argmax(logits, axis=-1)

        # Replace -100 in labels
        labels = pred.label_ids
        labels[labels == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.batch_decode(pred_ids)
        label_str = processor.batch_decode(labels, group_tokens=False)

        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    return compute_metrics


# ------------------------------------------------------------------ #
#  Main training loop
# ------------------------------------------------------------------ #

def train(config_path: str = "training/config.yaml") -> None:
    """Run the full training pipeline."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    train_cfg = cfg["training"]
    audio_cfg = cfg["audio"]

    # ---- Gather transcripts for vocab building ----
    all_transcripts = []
    for csv_name in [paths["train_csv"], paths["val_csv"]]:
        csv_path = Path(csv_name)
        if csv_path.exists():
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    all_transcripts.append(row["transcription"])

    if not all_transcripts:
        logger.error("No transcripts found. Run dataset_builder.py first.")
        return

    logger.info(f"Building vocab from {len(all_transcripts)} transcripts")

    # ---- Load model & processor ----
    model, processor = load_model_and_processor(
        config_path=config_path,
        transcripts=all_transcripts,
    )

    # ---- Datasets ----
    audio_dir = paths["audio_dir"]
    train_dataset = ASRDataset(
        csv_path=paths["train_csv"],
        audio_dir=audio_dir,
        processor=processor,
        max_duration_s=audio_cfg["max_duration_s"],
        min_duration_s=audio_cfg["min_duration_s"],
        sample_rate=audio_cfg["sample_rate"],
    )
    val_dataset = ASRDataset(
        csv_path=paths["val_csv"],
        audio_dir=audio_dir,
        processor=processor,
        max_duration_s=audio_cfg["max_duration_s"],
        min_duration_s=audio_cfg["min_duration_s"],
        sample_rate=audio_cfg["sample_rate"],
    )

    # ---- Data collator ----
    data_collator = DataCollatorCTCWithPadding(processor=processor)

    # ---- Training arguments ----
    output_dir = paths["output_dir"]
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        warmup_steps=train_cfg["warmup_steps"],
        weight_decay=train_cfg["weight_decay"],
        max_grad_norm=train_cfg["max_grad_norm"],
        eval_strategy=train_cfg["evaluation_strategy"],
        save_strategy=train_cfg["save_strategy"],
        logging_steps=train_cfg["logging_steps"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        fp16=train_cfg["fp16"],
        dataloader_num_workers=train_cfg["dataloader_num_workers"],
        seed=train_cfg["seed"],
        logging_dir=paths["log_dir"],
        save_total_limit=3,
        report_to="none",
        remove_unused_columns=False,
    )

    # ---- Trainer ----
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics_factory(processor),
        processing_class=processor,
    )

    # ---- Train ----
    logger.info("Starting training...")
    train_result = trainer.train()

    # ---- Save best & last ----
    logger.info("Saving checkpoints...")
    trainer.save_model(str(Path(output_dir) / "checkpoint_best"))
    trainer.save_state()

    # Also save as checkpoint_last
    model.save_pretrained(str(Path(output_dir) / "checkpoint_last"))
    processor.save_pretrained(str(Path(output_dir) / "checkpoint_last"))

    # Save processor alongside best checkpoint
    processor.save_pretrained(str(Path(output_dir) / "checkpoint_best"))

    # ---- Log final metrics ----
    metrics = train_result.metrics
    logger.info(f"Training complete. Metrics: {metrics}")

    # ---- Evaluate on validation set ----
    logger.info("Running final evaluation...")
    eval_metrics = trainer.evaluate()
    logger.info(f"Validation metrics: {eval_metrics}")

    logger.info("Done.")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Wav2Vec2 with LoRA for Maithili ASR")
    parser.add_argument(
        "--config", default="training/config.yaml", help="Path to config YAML"
    )
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
