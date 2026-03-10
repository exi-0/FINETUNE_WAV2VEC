# Maithili ASR — Fine-Tune IndicWav2Vec with LoRA

End-to-end pipeline for fine-tuning the [IndicWav2Vec](https://github.com/AI4Bharat/IndicWav2Vec) pretrained wav2vec2 model on Maithili speech data using **parameter-efficient fine-tuning** (LoRA / QLoRA) via HuggingFace Transformers + PEFT.

---

## Project Structure

```
Fine_Tune_Maithili_ASR/
├── data/
│   ├── audio/              # Preprocessed WAV files (16 kHz mono)
│   └── transcripts/        # transcript.txt generated from JSON
├── scripts/
│   ├── parse_json.py       # JSON → transcript.txt
│   ├── dataset_builder.py  # Validate, compute stats, split CSV
│   └── audio_preprocess.py # Verify / resample / convert audio
├── training/
│   ├── config.yaml         # All hyperparameters & paths
│   ├── model_loader.py     # Fairseq→HF conversion, tokenizer, LoRA
│   └── train_lora.py       # HF Trainer-based LoRA fine-tuning
├── inference/
│   └── transcribe.py       # Single-file inference CLI
├── utils/
│   ├── audio_utils.py      # Audio I/O helpers
│   ├── dataset_utils.py    # Splitting, CSV I/O
│   └── logging_utils.py    # Structured logging
├── checkpoints/            # Saved model checkpoints
├── logs/                   # Training & processing logs
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Verify paths in `training/config.yaml`

Edit the config file to set:

- `pretrained_checkpoint` — path to `indicw2v_large_pretrained.pt`
- `audio_dir` — where your processed WAVs live (after preprocessing)
- CSV paths (defaults work if you follow the pipeline below)

---

## Dataset Preparation

**Multi-dataset support:** Place all dataset folders (Female HC, Female NHC, Male HC, Male NHC, etc.) under a root like `D:\Download\DATA\`. Each folder should contain `IISc_SYSPIN_Data\<name>\wav` and `*_Transcripts.json`.

### Option A — Run full pipeline

```bash
python scripts/run_pipeline.py
# Or with custom data root:
python scripts/run_pipeline.py --data_root D:\Download\DATA
```

### Option B — Run steps individually

**Step 1 — Parse JSON transcripts**

```bash
python scripts/parse_json.py --data_root D:\Download\DATA
```

Recursively finds `wav` folders and `*_Transcripts.json`, outputs `data/transcripts/transcript.txt` with format `data/audio/<file_id>.wav|<text>`.

**Step 2 — Preprocess audio**

```bash
python scripts/audio_preprocess.py --data_root D:\Download\DATA
```

Collects all WAV files from wav folders, resamples to 16 kHz mono, saves to `data/audio`.

**Step 3 — Build dataset & split**

```bash
python scripts/dataset_builder.py
```

Produces:

- `data/train.csv` (80%)
- `data/val.csv` (10%)
- `data/test.csv` (10%)
- `data/dataset_stats.txt` (total samples, duration, vocabulary size, unique characters)

---

## Training

```bash
python training/train_lora.py --config training/config.yaml
```

### What happens

1. Builds a character-level CTC vocabulary from training transcripts.
2. Converts the Fairseq `.pt` checkpoint to HuggingFace `Wav2Vec2ForCTC`.
3. Freezes the feature extractor CNN.
4. Applies LoRA adapters to attention projection layers (`q_proj`, `k_proj`, `v_proj`, `out_proj`).
5. Trains with CTC loss using the HuggingFace Trainer.
6. Saves `checkpoint_best` and `checkpoint_last` under `checkpoints/`.

### Key hyperparameters (from `config.yaml`)

| Parameter | Value |
|---|---|
| Epochs | 20 |
| Learning rate | 3e-5 |
| Batch size | 2 |
| Gradient accumulation | 8 |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Optimizer | AdamW |

### QLoRA (GPU only)

To enable 4-bit quantized training, set `qlora.enabled: true` in `config.yaml`. Requires a CUDA GPU and `bitsandbytes`.

---

## Inference

**Single file:**
```bash
python inference/transcribe.py sample.wav --checkpoint checkpoints/checkpoint_best
```

**Batch folder:**
```bash
python inference/transcribe.py --input_dir path/to/wavs --output predictions.csv
```

**Output (single):**
```
Recognized text:
क्एंट्री पिता हरैदक पात में घेर के चाउर क आंटा छेना आ गुड़ द के बनबै छै
```

---

## Metrics & Evaluation

**Training metrics** (`logs/training_metrics.csv`): epoch, train_loss, val_loss, WER, CER

**Baseline** (`logs/baseline_metrics.txt`): WER, CER, MER, WIL, WIP before fine-tuning

**Final** (`logs/final_metrics.txt`): WER, CER, MER, WIL, WIP after fine-tuning + comparison table

**Demo** (`logs/demo_predictions.csv`): 5 random test samples with ground truth, before, and after predictions

| Metric | Description        |
| ------ | ------------------ |
| WER    | Word Error Rate    |
| CER    | Character Error Rate |
| MER    | Match Error Rate   |
| WIL    | Word Information Lost |
| WIP    | Word Information Preserved |

---

## Expected Results

On the SYSPIN Maithili male speaker dataset:

- With 20 epochs of LoRA fine-tuning, expect WER to decrease significantly from the initial baseline.
- Final WER depends on dataset size; with a few hundred utterances expect WER in the 30-50% range.
- Larger datasets and longer training will improve results further.

---

## Requirements

See `requirements.txt` for the full list. Core dependencies:

- Python ≥ 3.9
- PyTorch
- transformers
- datasets
- peft
- torchaudio
- accelerate
- evaluate
- jiwer
- pyyaml
