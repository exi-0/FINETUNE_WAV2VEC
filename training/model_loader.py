"""Load IndicWav2Vec pretrained checkpoint and convert to HuggingFace Wav2Vec2.

This module handles:
1. Converting a Fairseq-style .pt checkpoint to HuggingFace Wav2Vec2ForCTC.
2. Building a CTC tokenizer from the training vocabulary.
3. Applying LoRA / QLoRA adapters via PEFT.
"""

import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import yaml
from transformers import (
    Wav2Vec2Config,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.logging_utils import setup_logger

logger = setup_logger("model_loader", log_dir="logs")


# ------------------------------------------------------------------ #
#  Vocabulary & tokenizer
# ------------------------------------------------------------------ #

def build_vocab(transcripts: List[str]) -> Dict[str, int]:
    """Build a character-level vocabulary from transcript strings.

    Special tokens: <pad>=0, <s>=1, </s>=2, <unk>=3, |=4 (word boundary).
    """
    chars = set()
    for text in transcripts:
        chars.update(text)

    # Sort for determinism
    chars = sorted(chars)

    vocab: Dict[str, int] = {
        "<pad>": 0,
        "<s>": 1,
        "</s>": 2,
        "<unk>": 3,
        "|": 4,
    }
    idx = len(vocab)
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = idx
            idx += 1

    return vocab


def create_tokenizer(vocab: Dict[str, int], save_dir: str) -> Wav2Vec2CTCTokenizer:
    """Create and save a CTC tokenizer from a vocabulary dict."""
    import json

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = save_dir / "vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_path),
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        word_delimiter_token="|",
    )
    tokenizer.save_pretrained(str(save_dir))
    logger.info(f"Tokenizer saved to {save_dir}  (vocab size: {len(vocab)})")
    return tokenizer


def create_processor(tokenizer: Wav2Vec2CTCTokenizer, save_dir: str) -> Wav2Vec2Processor:
    """Create a Wav2Vec2Processor (feature extractor + tokenizer)."""
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=16000,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    )
    processor = Wav2Vec2Processor(
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
    )
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(str(save_dir))
    logger.info(f"Processor saved to {save_dir}")
    return processor


# ------------------------------------------------------------------ #
#  Fairseq → HuggingFace weight conversion
# ------------------------------------------------------------------ #

def _map_fairseq_key(key: str) -> Optional[str]:
    """Map a single Fairseq wav2vec2 key to HuggingFace naming convention.

    Returns None if the key should be skipped.
    """
    # Pretrain-only heads — skip
    if any(s in key for s in ("quantizer", "project_q", "final_proj")):
        return None

    # ---- mask embedding ----
    if key == "mask_emb":
        return "wav2vec2.masked_spec_embed"

    # ---- feature projection layer norm (top-level layer_norm) ----
    if key == "layer_norm.weight":
        return "wav2vec2.feature_projection.layer_norm.weight"
    if key == "layer_norm.bias":
        return "wav2vec2.feature_projection.layer_norm.bias"

    # ---- post_extract_proj → feature_projection.projection ----
    if key.startswith("post_extract_proj."):
        suffix = key[len("post_extract_proj."):]
        return f"wav2vec2.feature_projection.projection.{suffix}"

    # ---- feature extractor conv layers ----
    # Fairseq: feature_extractor.conv_layers.N.0.weight  → conv.weight
    #          feature_extractor.conv_layers.N.0.bias    → (skip — HF has no conv bias)
    #          feature_extractor.conv_layers.N.2.1.weight → layer_norm.weight
    #          feature_extractor.conv_layers.N.2.1.bias   → layer_norm.bias
    m = re.match(r"feature_extractor\.conv_layers\.(\d+)\.0\.weight", key)
    if m:
        return f"wav2vec2.feature_extractor.conv_layers.{m.group(1)}.conv.weight"
    m = re.match(r"feature_extractor\.conv_layers\.(\d+)\.0\.bias", key)
    if m:
        return None  # HF conv layers have no bias in layer-norm mode
    m = re.match(r"feature_extractor\.conv_layers\.(\d+)\.2\.1\.(weight|bias)", key)
    if m:
        return f"wav2vec2.feature_extractor.conv_layers.{m.group(1)}.layer_norm.{m.group(2)}"

    # ---- positional conv ----
    if key == "encoder.pos_conv.0.bias":
        return "wav2vec2.encoder.pos_conv_embed.conv.bias"
    if key == "encoder.pos_conv.0.weight_g":
        return "wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original0"
    if key == "encoder.pos_conv.0.weight_v":
        return "wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original1"

    # ---- encoder layer norm (top-level) ----
    if key.startswith("encoder.layer_norm."):
        suffix = key[len("encoder.layer_norm."):]
        return f"wav2vec2.encoder.layer_norm.{suffix}"

    # ---- encoder transformer layers ----
    m = re.match(r"encoder\.layers\.(\d+)\.(.*)", key)
    if m:
        layer_idx = m.group(1)
        rest = m.group(2)
        # Attention projections
        rest = rest.replace("self_attn.", "attention.")
        # Layer norms
        rest = rest.replace("self_attn_layer_norm", "layer_norm")
        # Feed-forward
        rest = re.sub(r"\bfc1\b", "feed_forward.intermediate_dense", rest)
        rest = re.sub(r"\bfc2\b", "feed_forward.output_dense", rest)
        return f"wav2vec2.encoder.layers.{layer_idx}.{rest}"

    # Unrecognised key — skip rather than inserting garbage
    return None


def convert_fairseq_checkpoint(
    checkpoint_path: str,
    vocab_size: int,
) -> Wav2Vec2ForCTC:
    """Load a Fairseq wav2vec2 .pt file and return a HuggingFace Wav2Vec2ForCTC model.

    Args:
        checkpoint_path: Path to the .pt checkpoint.
        vocab_size: Size of CTC vocabulary.

    Returns:
        Wav2Vec2ForCTC model with pretrained encoder weights.
    """
    logger.info(f"Loading Fairseq checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Fairseq checkpoints store weights under 'model'
    fairseq_state = ckpt.get("model", ckpt)

    # Detect architecture params from checkpoint
    # Count encoder layers by looking for layer indices
    layer_indices = set()
    for k in fairseq_state.keys():
        m = re.search(r"encoder\.layers\.(\d+)\.", k)
        if m:
            layer_indices.add(int(m.group(1)))
    num_layers = max(layer_indices) + 1 if layer_indices else 24

    # Detect hidden size from a known weight
    hidden_size = 1024  # default for large
    for k, v in fairseq_state.items():
        if "post_extract_proj.weight" in k:
            hidden_size = v.shape[0]
            break

    logger.info(f"Detected architecture: {num_layers} layers, hidden={hidden_size}")

    # Build HuggingFace config
    config = Wav2Vec2Config(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=16 if hidden_size == 1024 else 12,
        intermediate_size=hidden_size * 4,
        vocab_size=vocab_size,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        do_stable_layer_norm=True,
        feat_extract_norm="layer",
        apply_spec_augment=True,
        mask_time_prob=0.05,
        mask_time_length=10,
    )

    model = Wav2Vec2ForCTC(config)

    # Map keys
    hf_state = OrderedDict()
    skipped = []
    for fs_key, tensor in fairseq_state.items():
        hf_key = _map_fairseq_key(fs_key)
        if hf_key is None:
            skipped.append(fs_key)
            continue
        hf_state[hf_key] = tensor

    # Load what we can
    missing, unexpected = model.load_state_dict(hf_state, strict=False)

    logger.info(f"Converted {len(hf_state)} parameters")
    if missing:
        logger.info(f"Missing keys (expected for CTC head): {len(missing)}")
    if unexpected:
        logger.info(f"Unexpected keys: {len(unexpected)}")

    return model


# ------------------------------------------------------------------ #
#  LoRA / QLoRA application
# ------------------------------------------------------------------ #

def apply_lora(model: Wav2Vec2ForCTC, config_path: str = "training/config.yaml"):
    """Wrap the model with LoRA adapters using PEFT.

    Args:
        model: The base Wav2Vec2ForCTC model.
        config_path: Path to the YAML config.

    Returns:
        PEFT-wrapped model.
    """
    from peft import LoraConfig, get_peft_model

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    lora_cfg = cfg["lora"]

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
    )

    model = get_peft_model(model, peft_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"LoRA applied -> trainable: {trainable_params:,} / {total_params:,} "
        f"({100 * trainable_params / total_params:.2f}%)"
    )
    return model


def load_model_and_processor(
    config_path: str = "training/config.yaml",
    transcripts: Optional[List[str]] = None,
) -> Tuple:
    """High-level helper: load checkpoint, build tokenizer, apply LoRA.

    Args:
        config_path: Path to config.yaml.
        transcripts: List of transcript strings for vocab building.

    Returns:
        (model, processor)
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Build vocabulary
    if transcripts is None:
        transcripts = []
    vocab = build_vocab(transcripts)
    vocab_size = len(vocab)

    # Create tokenizer & processor
    tokenizer = create_tokenizer(vocab, cfg["paths"]["output_dir"])
    processor = create_processor(tokenizer, cfg["paths"]["output_dir"])

    # Convert Fairseq checkpoint
    model = convert_fairseq_checkpoint(
        cfg["paths"]["pretrained_checkpoint"],
        vocab_size=vocab_size,
    )

    # Freeze feature extractor
    if cfg["model"]["freeze_feature_extractor"]:
        model.freeze_feature_encoder()
        logger.info("Feature extractor frozen")

    # Apply LoRA
    if cfg["lora"]["enabled"]:
        model = apply_lora(model, config_path)

    return model, processor
