"""Inference script: transcribe single file or batch folder.

Usage:
    Single file:  python inference/transcribe.py audio.wav [--checkpoint checkpoints/checkpoint_best]
    Batch folder: python inference/transcribe.py --input_dir path/to/wavs --checkpoint checkpoints/checkpoint_best
"""

import argparse
import csv
import sys
from pathlib import Path

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.audio_utils import load_audio
from utils.logging_utils import setup_logger

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

logger = setup_logger("transcribe", log_dir="logs")

SAMPLE_RATE = 16000


def load_model(checkpoint_dir: str):
    """Load fine-tuned model and processor. Handles PEFT LoRA adapters."""
    checkpoint_dir = Path(checkpoint_dir)
    processor = Wav2Vec2Processor.from_pretrained(str(checkpoint_dir))

    adapter_config = checkpoint_dir / "adapter_config.json"
    if adapter_config.exists():
        from peft import PeftModel
        from transformers import Wav2Vec2Config

        config_path = checkpoint_dir / "config.json"
        if config_path.exists():
            config = Wav2Vec2Config.from_pretrained(str(checkpoint_dir))
        else:
            config = Wav2Vec2Config(vocab_size=len(processor.tokenizer))

        base_model = Wav2Vec2ForCTC(config)
        model = PeftModel.from_pretrained(base_model, str(checkpoint_dir))
        model = model.merge_and_unload()
        logger.info("Loaded PEFT LoRA model")
    else:
        model = Wav2Vec2ForCTC.from_pretrained(str(checkpoint_dir))
        logger.info("Loaded HuggingFace model")

    model.eval()
    return model, processor


def transcribe_file(
    audio_path: str,
    model,
    processor,
    sample_rate: int = SAMPLE_RATE,
) -> str:
    """Transcribe a single audio file."""
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    waveform, sr = load_audio(str(audio_path), target_sr=sample_rate)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    waveform = waveform.squeeze(0)

    inputs = processor(
        waveform.numpy(),
        sampling_rate=sample_rate,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():
        logits = model(**inputs).logits

    pred_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(pred_ids)[0]
    return transcription


def transcribe_folder(
    input_dir: str,
    model,
    processor,
    output_csv: str = None,
    sample_rate: int = SAMPLE_RATE,
):
    """Transcribe all WAV files in a folder. Optionally save to CSV."""
    input_dir = Path(input_dir)
    wav_files = sorted(input_dir.glob("*.wav"))
    if not wav_files:
        logger.warning(f"No WAV files in {input_dir}")
        return []

    iterator = tqdm(wav_files, desc="Transcribing") if HAS_TQDM else wav_files
    results = []

    for wav_path in iterator:
        try:
            text = transcribe_file(str(wav_path), model, processor, sample_rate)
            results.append((wav_path.name, text))
        except Exception as e:
            logger.warning(f"Failed {wav_path.name}: {e}")
            results.append((wav_path.name, ""))

    if output_csv:
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file_id", "transcription"])
            for name, text in results:
                file_id = Path(name).stem
                w.writerow([file_id, text])
        logger.info(f"Saved transcriptions to {output_csv}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio with fine-tuned Maithili ASR model"
    )
    parser.add_argument(
        "audio",
        nargs="?",
        help="Path to single WAV file",
    )
    parser.add_argument(
        "--input_dir",
        help="Path to folder of WAV files (batch mode)",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/checkpoint_best",
        help="Model checkpoint path",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output CSV path for batch mode",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=SAMPLE_RATE,
        help="Sample rate",
    )
    args = parser.parse_args()

    if args.input_dir:
        model, processor = load_model(args.checkpoint)
        results = transcribe_folder(
            args.input_dir, model, processor,
            output_csv=args.output,
            sample_rate=args.sample_rate,
        )
        for name, text in results:
            print(f"{name}: {text}")
    elif args.audio:
        model, processor = load_model(args.checkpoint)
        text = transcribe_file(args.audio, model, processor, args.sample_rate)
        print(f"\nRecognized text:\n{text}\n")
    else:
        parser.error("Provide either a single audio file or --input_dir for batch mode")


if __name__ == "__main__":
    main()
