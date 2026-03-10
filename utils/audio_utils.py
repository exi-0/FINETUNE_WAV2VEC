"""Audio utility functions for loading, validating, and resampling audio.

Uses soundfile for I/O (torchaudio 2.10+ requires TorchCodec). Converts to
torch tensors for compatibility with the rest of the pipeline.
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torchaudio

try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False


def _load_with_soundfile(filepath: str) -> Tuple[np.ndarray, int]:
    """Load audio with soundfile. Returns (data, sample_rate)."""
    data, sr = sf.read(filepath, dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    return data.T, sr  # (channels, samples) for torch compatibility


def _load_with_torchaudio(filepath: str) -> Tuple[torch.Tensor, int]:
    """Fallback: load with torchaudio."""
    waveform, sr = torchaudio.load(str(filepath))
    return waveform, sr


def load_audio(filepath: str, target_sr: int = 16000) -> Tuple[torch.Tensor, int]:
    """Load an audio file and resample to target sample rate if needed.

    Args:
        filepath: Path to the WAV file.
        target_sr: Desired sample rate (default 16 000 Hz).

    Returns:
        Tuple of (waveform tensor [1, T], sample_rate).
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {filepath}")

    if HAS_SOUNDFILE:
        data, sr = _load_with_soundfile(str(path))
        waveform = torch.from_numpy(data).float()
    else:
        waveform, sr = _load_with_torchaudio(str(path))

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
        sr = target_sr

    return waveform, sr


def get_audio_duration(filepath: str) -> float:
    """Return audio duration in seconds."""
    if HAS_SOUNDFILE:
        info = sf.info(filepath)
        return info.frames / info.samplerate
    waveform, sr = load_audio(filepath)
    return waveform.shape[-1] / sr


def validate_audio(filepath: str) -> dict:
    """Validate an audio file and return its properties.

    Uses soundfile for reliable WAV I/O (avoids torchaudio 2.10 TorchCodec requirement).

    Returns:
        Dict with keys: valid, format, sample_rate, channels, duration_s, frames.
    """
    path = Path(filepath)
    result = {
        "valid": False,
        "path": str(path),
        "format": path.suffix.lower(),
        "sample_rate": None,
        "channels": None,
        "duration_s": None,
        "frames": None,
        "error": None,
    }

    if not path.exists():
        result["error"] = "File not found"
        return result

    try:
        if HAS_SOUNDFILE:
            info = sf.info(str(path))
            result["sample_rate"] = info.samplerate
            result["channels"] = info.channels
            result["frames"] = info.frames
            result["duration_s"] = info.frames / info.samplerate
        else:
            waveform, sr = load_audio(str(path))
            result["sample_rate"] = sr
            result["channels"] = waveform.shape[0]
            result["frames"] = waveform.shape[-1]
            result["duration_s"] = waveform.shape[-1] / sr
        result["valid"] = True
    except Exception as e:
        result["error"] = str(e)

    return result


def save_audio(filepath: str, waveform: torch.Tensor, sample_rate: int) -> None:
    """Save waveform to WAV file."""
    if HAS_SOUNDFILE:
        data = waveform.numpy()
        if data.ndim == 1:
            data = data.reshape(1, -1)
        sf.write(filepath, data.T, sample_rate, subtype="PCM_16")
    else:
        torchaudio.save(filepath, waveform, sample_rate)
