# Maithili ASR Fine-Tuning: Technical Implementation Guide

This document explains the technical implementation of the Maithili Automatic Speech Recognition (ASR) fine-tuning pipeline using IndicWav2Vec and LoRA. It is intended for ML engineers working with this repository.

---

## 1. Project Overview

**Goal:** Fine-tune the IndicWav2Vec pretrained model for Maithili ASR using **LoRA** (Low-Rank Adaptation), a parameter-efficient fine-tuning method.

The pipeline:
- Uses the SYSPIN Maithili dataset (IISc format with multiple speaker subsets: Female/Male, HC/NHC)
- Converts the Fairseq-format IndicWav2Vec checkpoint to HuggingFace `Wav2Vec2ForCTC`
- Applies LoRA adapters to attention layers instead of full fine-tuning
- Trains with CTC (Connectionist Temporal Classification) loss
- Evaluates using WER and CER metrics

**Key benefits of LoRA:**
- Trains only ~1% of parameters
- Reduces memory and compute requirements
- Preserves pretrained knowledge while adapting to Maithili

---

## 2. Dataset Pipeline

### Data Flow Diagram

```
Raw DATA (D:\Download\DATA\)
    │
    │  IISc_SYSPIN_Data/<name>/wav/*.wav
    │  IISc_SYSPIN_Data/<name>/*_Transcripts.json
    │
    ▼
┌─────────────────────┐
│  parse_json.py      │  Recursively finds wav + *_Transcripts.json pairs
│                     │  Extracts "Transcripts" dict, matches JSON key → .wav
│                     │  Normalizes Devanagari spacing (NFC, collapse spaces)
└─────────────────────┘
    │
    ▼  data/transcripts/transcript.txt
    │  Format: data/audio/<file_id>.wav|<transcription>
    │
┌─────────────────────┐
│  audio_preprocess.py│  Finds all wav folders under data_root
│                     │  Validates, resamples to 16 kHz, converts to mono
│                     │  Saves to data/audio/
└─────────────────────┘
    │
    ▼  data/audio/*.wav (16 kHz mono)
    │
┌─────────────────────┐
│  dataset_builder.py │  Loads transcript.txt (pipe or tab format)
│                     │  Validates audio exists, computes stats
│                     │  Splits 80/10/10 → train/val/test CSV
└─────────────────────┘
    │
    ▼  data/train.csv, data/val.csv, data/test.csv
       data/dataset_stats.txt
```

### Dataset Details

| Aspect | Description |
| ------ | ----------- |
| **Source** | IISc SYSPIN Maithili (Female HC, Female NHC, Male HC, Male NHC) |
| **Format** | Multi-dataset: recursively finds `wav` + `*_Transcripts.json` under `data_root` |
| **Transcript extraction** | JSON `Transcripts` dict: key = file_id (no extension), value has `Transcript` field |
| **Audio format** | 16 kHz mono WAV (target_sr=16000) |
| **Output format** | `audio_path\|text` (e.g. `data/audio/IISc_SYSPINProject_mai_m_FOOD_00530.wav\|क्एंट्री पिता...`) |
| **Missing audio** | Entries with no matching .wav are skipped |
| **Devanagari normalization** | NFC normalization, collapse multiple spaces; punctuation preserved |

### Splitting Strategy

- **Ratios:** 80% train, 10% validation, 10% test
- **Method:** `train_val_test_split()` in `utils/dataset_utils.py`
- **Reproducibility:** Random seed 42, shuffle before split
- **CSV format:** `file_id,transcription` per row

### Dataset Statistics (from `dataset_builder.py`)

Written to `data/dataset_stats.txt`:
- Total samples
- Total duration (hours)
- Average audio length (seconds)
- Vocabulary size (unique words)
- Unique characters (character vocabulary for CTC)

### Duration Filtering

- **Training:** `max_duration_s: 20.0`, `min_duration_s: 0.5`
- Clips waveforms longer than 20s in `ASRDataset.__getitem__`

---

## 3. Model Architecture

### IndicWav2Vec Overview

IndicWav2Vec is a wav2vec 2.0-style model pretrained on Indian languages. The architecture follows the standard Wav2Vec2 design.

```
                    Audio waveform (raw samples)
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  FEATURE EXTRACTOR (CNN)                                         │
│  - 7 convolutional layers with layer normalization              │
│  - Stride 5, 2, 2, 2, 2, 2, 2 → ~320x downsampling in time       │
│  - feat_extract_norm="layer"                                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼  Acoustic features (hidden_size × T/320)
┌─────────────────────────────────────────────────────────────────┐
│  FEATURE PROJECTION                                              │
│  - post_extract_proj: linear projection                          │
│  - layer_norm                                                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  POSITIONAL CONVOLUTIONAL EMBEDDING                              │
│  - Conv1d for positional encoding                               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  TRANSFORMER ENCODER (24 layers)                                 │
│  - hidden_size: 1024                                             │
│  - num_attention_heads: 16                                       │
│  - intermediate_size: 4096 (4 × hidden_size)                     │
│  - do_stable_layer_norm: True                                    │
│  - SpecAugment: mask_time_prob=0.05, mask_time_length=10         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼  Contextual representations
┌─────────────────────────────────────────────────────────────────┐
│  CTC HEAD (lm_head)                                              │
│  - Linear: hidden_size → vocab_size                              │
│  - Vocab built from Maithili transcripts (character-level)       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    Logits over vocabulary
                              │
                              ▼
                    CTC Decoding → Text prediction
```

### Component Roles

| Component | Role |
| --------- | ---- |
| **Feature extractor** | Converts raw waveform to acoustic representations; frozen during LoRA training |
| **Feature projection** | Projects CNN output to encoder dimension |
| **Positional embedding** | Encodes temporal position for the transformer |
| **Transformer encoder** | Models long-range dependencies; LoRA adapters injected here |
| **CTC head** | Maps encoder output to character probabilities; trained from scratch (random init, then trained) |

---

## 4. Transformer Encoder Details

### Architecture (from `model_loader.py` Wav2Vec2Config)

- **Layers:** 24
- **Hidden size:** 1024
- **Attention heads:** 16 (head_dim = 64)
- **Intermediate size:** 4096 (FFN hidden = 4 × hidden_size)

### Self-Attention

Each layer computes:
- **Q, K, V:** Linear projections of the input (these are the LoRA target modules: `q_proj`, `k_proj`, `v_proj`)
- **Attention scores:** Softmax(QK^T / √d_k)
- **Output:** Attention(Q,K,V) → projection via `out_proj`

### Multi-Head Attention

- 16 heads process the sequence in parallel
- Each head: 64-dimensional
- Concatenated and projected by `out_proj` (LoRA target)

### Feed-Forward Layers

- **FC1 (intermediate_dense):** 1024 → 4096, GELU
- **FC2 (output_dense):** 4096 → 1024

### Layer Normalization

- Pre-LN: LayerNorm before attention and FFN
- `do_stable_layer_norm: True` for training stability

### Positional Embeddings

- Convolutional positional encoding (`pos_conv_embed`)
- Injects position information before the transformer layers

### Why Transformers for Speech?

1. **Long-range dependencies:** Captures context across the utterance
2. **Parallel computation:** Efficient training vs. RNNs
3. **Pretraining:** SSL on unlabeled speech transfers well to ASR
4. **Attention:** Learns to focus on relevant frames for each output

---

## 5. LoRA Fine-Tuning Method

### Overview

**LoRA (Low-Rank Adaptation)** keeps original weights frozen and adds low-rank matrices to selected layers. Only the low-rank matrices are trained.

### Mathematical Formulation

For a weight matrix **W** (e.g. in `q_proj`, `v_proj`, `k_proj`, `out_proj`):

```
W' ≈ W + B·A
```

Where:
- **W** = original frozen weight matrix (d × k)
- **B** = down-projection matrix (d × r)
- **A** = up-projection matrix (r × k)
- **r** = LoRA rank (r << min(d,k))

Forward pass:
```
output = x · W + x · (B · A) · scaling
```

`scaling` = alpha / r (PEFT convention).

### Project Configuration (from `config.yaml`)

| Parameter | Value | Meaning |
| --------- | ----- | ------- |
| `r` | 16 | LoRA rank |
| `alpha` | 32 | Scaling factor (effective lr scaling = alpha/r = 2) |
| `dropout` | 0.05 | Dropout on LoRA activations |
| `target_modules` | q_proj, v_proj, k_proj, out_proj | Attention projection layers |

### LoRA Rank (r=16)

- Smaller r → fewer parameters, faster, less capacity
- Larger r → more parameters, more capacity
- r=16 is a common choice for large models

### Alpha Scaling

- `alpha=32` with `r=16` gives scaling 2
- LoRA output is scaled by alpha/r before adding to original output
- Tunes the influence of LoRA vs. frozen weights

### Dropout (0.05)

- Applied to LoRA branch activations
- Reduces overfitting to the fine-tuning set

### Parameter Efficiency

- Original: 4 matrices per layer × 24 layers = 96 large matrices
- LoRA: 4 × 2 matrices (A, B) per layer, each of rank r
- For d=1024, k=1024: full update ≈ 4M params/layer; LoRA ≈ 2×(1024×16 + 16×1024) ≈ 65K params per layer for the 4 projections combined
- Total trainable params ≈ 3.1M vs. 318M total

---

## 6. Parameter Statistics

### Typical Values (from `model_loader.py` logging)

```
Trainable parameters: ~3,145,728
Total parameters:     ~318,705,914
Trainable percentage: ~0.99%
```

### Interpretation

| Metric | Meaning |
| ------ | ------- |
| **Trainable** | LoRA A and B matrices + CTC head (CTC head is small) |
| **Total** | Full model including frozen encoder and feature extractor |
| **~0.99%** | Only this fraction is updated during training |

### Why LoRA is Efficient

1. **Memory:** Gradients and optimizer states only for trainable params
2. **Speed:** Fewer backward passes through large matrices
3. **Stability:** Frozen backbone keeps pretrained features
4. **Transfer:** Small adapters are easier to store and swap (e.g. per language)

---

## 7. Training Pipeline

### Step-by-Step Flow

```
1. GATHER TRANSCRIPTS
   - Load train.csv and val.csv
   - Collect all "transcription" strings for vocabulary building

2. BUILD TOKENIZER
   - Character-level vocab from unique chars in transcripts
   - Special tokens: <pad>=0, <s>=1, </s>=2, <unk>=3, |=4 (word boundary)
   - Wav2Vec2CTCTokenizer with word_delimiter_token="|"

3. CREATE PROCESSOR
   - Wav2Vec2FeatureExtractor (sampling_rate=16000, do_normalize=True)
   - Wav2Vec2Processor = feature_extractor + tokenizer

4. CONVERT FAIRSEQ CHECKPOINT
   - Load indicw2v_large_pretrained.pt
   - Map Fairseq keys → HuggingFace keys
   - Build Wav2Vec2ForCTC with vocab_size from tokenizer
   - Load encoder weights; CTC head randomly initialized

5. FREEZE FEATURE EXTRACTOR
   - model.freeze_feature_encoder()
   - CNN layers are not updated

6. INJECT LORA LAYERS
   - PEFT get_peft_model with LoraConfig
   - Target: q_proj, v_proj, k_proj, out_proj in each encoder layer

7. BASELINE EVALUATION (optional)
   - Run inference on test set before training
   - Save metrics to logs/baseline_metrics.txt

8. TRAIN
   - HuggingFace Trainer
   - CTC loss (cross-entropy over frame-level predictions)
   - AdamW optimizer
   - Evaluation every epoch; WER used for model selection

9. SAVE CHECKPOINTS
   - checkpoint_best (best validation WER)
   - checkpoint_last

10. POST-TRAINING EVALUATION
    - Run inference on test set
    - Save to logs/final_metrics.txt
    - Generate before/after comparison table
```

### Training Loop (Conceptual)

1. **Forward:** Audio → feature extractor → encoder (+ LoRA) → CTC head → logits
2. **CTC loss:** Frame-level cross-entropy; labels padded with -100 (ignored)
3. **Backward:** Gradients only through LoRA params and CTC head
4. **Optimizer step:** AdamW updates trainable parameters
5. **Evaluation:** Decode logits → text, compute WER and CER on validation set

---

## 8. Training Hyperparameters

| Parameter | Value | Role |
| --------- | ----- | ---- |
| **epochs** | 20 | Number of full passes over the training set |
| **learning_rate** | 3e-5 | Standard for fine-tuning; lower than pretraining |
| **batch_size** | 2 | Per-device batch size (small due to long sequences) |
| **gradient_accumulation_steps** | 8 | Effective batch = 2 × 8 = 16 |
| **warmup_steps** | 500 | Linear LR warmup for stability |
| **weight_decay** | 0.01 | L2 regularization |
| **max_grad_norm** | 1.0 | Gradient clipping |
| **fp16** | false | Mixed precision (off for CPU compatibility) |
| **seed** | 42 | Reproducibility |

### Why These Matter for Speech Models

- **Small batch size:** Long audio → large memory per sample
- **Gradient accumulation:** Simulates larger batch without OOM
- **Low LR:** Preserves pretrained weights while adapting
- **Warmup:** Avoids early instability
- **Weight decay:** Regularization for limited data
- **Gradient clipping:** Prevents exploding gradients on long sequences

---

## 9. Evaluation Metrics

### Word Error Rate (WER)

```
WER = (S + D + I) / N
```

- **S** = substitutions (wrong word)
- **D** = deletions (missing word)
- **I** = insertions (extra word)
- **N** = number of words in reference

WER ∈ [0, ∞); lower is better. Implemented via `jiwer.wer()`.

### Character Error Rate (CER)

```
CER = (S + D + I) / N
```

Same formula at character level. Better for morphologically rich scripts (e.g. Devanagari). Implemented via `jiwer.cer()`.

### Additional Metrics (from `utils/eval_metrics.py`)

| Metric | Description |
| ------ | ----------- |
| **MER** | Match Error Rate |
| **WIL** | Word Information Lost |
| **WIP** | Word Information Preserved |

Computed using the `jiwer` library.

---

## 10. Inference Pipeline

### Single-File / Batch Flow

```
Audio file(s) (.wav)
        │
        ▼
┌───────────────────┐
│ load_audio()      │  Load, resample to 16kHz, mono
└───────────────────┘
        │
        ▼  waveform [1, T]
┌───────────────────┐
│ Processor         │  Feature extractor: raw → input_values
│ (feature_extract) │  No tokenization for input
└───────────────────┘
        │
        ▼  input_values [batch, seq_len, feat_dim]
┌───────────────────┐
│ Model forward     │  Wav2Vec2ForCTC (with merged LoRA)
│                   │  Returns logits [batch, seq_len, vocab_size]
└───────────────────┘
        │
        ▼
┌───────────────────┐
│ argmax + decode   │  pred_ids = argmax(logits, dim=-1)
│ (processor)       │  processor.batch_decode() → text
└───────────────────┘
        │
        ▼
Transcription text
```

### CTC Decoding

- **Greedy:** argmax per frame (used in this project)
- **No external LM:** Character-level CTC, no language model rescoring
- **Collapse:** Repeated characters and blanks merged by `batch_decode` (CTC collapse)

---

## 11. Performance Considerations

### Why Preprocessing is Required

1. **Sample rate:** Model expects 16 kHz; mismatched SR degrades performance
2. **Mono:** Model expects single-channel; stereo averaged or rejected
3. **Consistency:** All data in one format simplifies training and evaluation

### CPU vs. GPU Training

- **CPU:** fp16 disabled, dataloader_num_workers=0; slower but usable for small runs
- **GPU:** fp16 can be enabled; much faster; recommended for full training
- **QLoRA:** 4-bit quantization for memory-constrained GPUs (requires `bitsandbytes`)

### Dataset Size Impact

- **Small (<1k hrs):** LoRA prevents overfitting vs. full fine-tuning
- **Medium (1–10k hrs):** LoRA still effective; may consider increasing r
- **Large:** Full fine-tuning can outperform; LoRA remains a good starting point

### LoRA Advantages

- Trains in low-resource settings
- Fast iteration (fewer parameters to update)
- Multiple adapters (e.g. per dialect) without storing full model copies
- Stable training due to frozen backbone

---

## 12. Expected Results

### Baseline vs. Fine-Tuned

| Stage | WER (typical) | CER (typical) |
| ----- | ------------- | ------------- |
| **Before fine-tuning** | High (e.g. 0.5–0.7) | High (e.g. 0.4–0.6) |
| **After LoRA fine-tuning** | Lower (e.g. 0.3–0.5) | Lower (e.g. 0.2–0.4) |

From README:
- 20 epochs of LoRA: substantial WER reduction
- Final WER ~30–50% with moderate dataset size
- Larger datasets and longer training improve further

### Output Artifacts

| File | Content |
| ---- | ------- |
| `logs/baseline_metrics.txt` | WER, CER, MER, WIL, WIP before training |
| `logs/final_metrics.txt` | Same metrics after training + comparison |
| `logs/training_metrics.csv` | Per-epoch train_loss, val_loss, WER, CER |
| `logs/demo_predictions.csv` | 5 random samples: ground truth, before, after |
| `checkpoints/checkpoint_best` | Best model by validation WER |
| `checkpoints/checkpoint_last` | Final epoch model |
