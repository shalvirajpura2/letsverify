"""
AI Image Detector — Primary classifier using HuggingFace model.

Production considerations:
  - Temperature scaling (T=1.8) prevents overconfident softmax output
  - Entropy-based uncertainty flag: high entropy = model is unsure
  - Low-confidence flag propagated to pipeline for adaptive weighting
  - Model loaded once at startup, reused across requests
  - Graceful fallback: returns score=0.5 + error key if model unavailable
"""

import numpy as np
from PIL import Image
import io
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

_model = None
_processor = None
_device = None

# Temperature scaling factor — higher = softer/more uncertain predictions.
# T=1.8 prevents claiming 99%+ confidence on borderline images.
_TEMPERATURE = 1.8

# Normalized entropy > 0.72 means the model's distribution is too flat to trust
_ENTROPY_UNCERTAIN_THRESHOLD = 0.72

_MIN_SIZE = 64


def _load_model():
    global _model, _processor, _device
    if _model is None:
        import os
        os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        import torch
        from transformers import AutoModelForImageClassification, AutoFeatureExtractor
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        model_name = "umm-maybe/AI-image-detector"
        _processor = AutoFeatureExtractor.from_pretrained(model_name)
        _model = AutoModelForImageClassification.from_pretrained(model_name)
        _model.to(_device)
        _model.eval()
    return _model, _processor, _device


def analyze_ai_model(image_bytes: bytes) -> dict:
    try:
        import torch
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        if img.width < _MIN_SIZE or img.height < _MIN_SIZE:
            return {
                "score": 0.5, "signal": "image too small for reliable analysis",
                "low_confidence": True, "entropy": 1.0, "error": "image_too_small"
            }

        model, processor, device = _load_model()
        inputs = processor(images=img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            scaled_logits = outputs.logits / _TEMPERATURE
            probs = torch.nn.functional.softmax(scaled_logits, dim=1)[0]

        ai_prob = float(probs[0])
        real_prob = float(probs[1])

        # Normalized entropy: 0 = confident, 1 = uncertain
        raw_entropy = -sum(p * np.log(p + 1e-12) for p in [ai_prob, real_prob])
        norm_entropy = raw_entropy / np.log(2)
        low_confidence = norm_entropy > _ENTROPY_UNCERTAIN_THRESHOLD

        if low_confidence:
            signal = "model prediction uncertain — borderline image"
        elif ai_prob > 0.78:
            signal = "model strongly indicates AI generation"
        elif ai_prob > 0.58:
            signal = "model suggests possible AI generation"
        elif real_prob > 0.78:
            signal = "model strongly indicates real photograph"
        elif real_prob > 0.58:
            signal = "model suggests likely real photograph"
        else:
            signal = "model prediction inconclusive"

        return {
            "score": round(ai_prob, 4),
            "ai_probability": round(ai_prob, 4),
            "real_probability": round(real_prob, 4),
            "entropy": round(float(norm_entropy), 4),
            "low_confidence": bool(low_confidence),
            "signal": signal,
            "model": "umm-maybe/AI-image-detector"
        }

    except Exception as e:
        return {
            "score": 0.5, "signal": "AI detection model unavailable",
            "low_confidence": True, "entropy": 1.0, "error": str(e)
        }
