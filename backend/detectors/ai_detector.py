import numpy as np
from PIL import Image
import io
import warnings
import os

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

_models = {}
_processors = {}
_device = None

_TEMPERATURE = 1.3
_ENTROPY_THRESHOLD = 0.65
_MIN_SIZE = 64

# Better model ensemble with diverse architectures
_MODEL_CONFIGS = [
    # Primary detector - high accuracy on modern AI
    {"name": "umm-maybe/AI-image-detector", "weight": 0.30, "ai_idx": 0},
    # SDXL/Midjourney specialist
    {"name": "Organika/sdxl-detector", "weight": 0.25, "ai_idx": 1},
    # General AI detector
    {"name": "Nahrawy/AIorNot", "weight": 0.20, "ai_idx": 1},
    # SDXL/FLUX detector
    {"name": "cmckinle/sdxl-flux-detector", "weight": 0.25, "ai_idx": 1},
]
_DEFAULT_MODEL_LIMIT = max(1, int(os.getenv("LETSVERIFY_AI_MODEL_LIMIT", "2")))


def _get_device():
    global _device
    if _device is None:
        import torch
        _device = "cuda" if torch.cuda.is_available() else "cpu"
    return _device


def _load_model(model_name):
    if model_name in _models:
        return _models[model_name], _processors[model_name]
    
    import torch
    from transformers import AutoModelForImageClassification, AutoFeatureExtractor, AutoImageProcessor
    
    device = _get_device()
    
    try:
        processor = AutoImageProcessor.from_pretrained(model_name, use_fast=True)
    except:
        processor = AutoFeatureExtractor.from_pretrained(model_name)
    
    model = AutoModelForImageClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()
    
    _models[model_name] = model
    _processors[model_name] = processor
    
    return model, processor


def _run_single_model(img, config):
    import torch
    
    try:
        model, processor = _load_model(config["name"])
        device = _get_device()
        
        inputs = processor(images=img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            scaled_logits = outputs.logits / _TEMPERATURE
            probs = torch.nn.functional.softmax(scaled_logits, dim=1)[0]
        
        ai_idx = config["ai_idx"]
        ai_prob = float(probs[ai_idx])
        
        return {"prob": ai_prob, "weight": config["weight"], "success": True}
    except Exception as e:
        return {"prob": 0.5, "weight": 0, "success": False, "error": str(e)}


def preload_ai_models() -> dict:
    loaded_models = []
    failed_models = []

    for config in _MODEL_CONFIGS[:_DEFAULT_MODEL_LIMIT]:
        model_name = config["name"]
        try:
            _load_model(model_name)
            loaded_models.append(model_name)
        except Exception as exc:
            failed_models.append({"name": model_name, "error": str(exc)})

    return {
        "loaded_models": loaded_models,
        "failed_models": failed_models,
        "device": _get_device(),
    }


def analyze_ai_model(image_bytes: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        if img.width < _MIN_SIZE or img.height < _MIN_SIZE:
            return {
                "score": 0.5,
                "signal": "image too small",
                "low_confidence": True,
                "error": "image_too_small"
            }
        
        results = []
        total_weight = 0
        models_used = []
        
        for config in _MODEL_CONFIGS[:_DEFAULT_MODEL_LIMIT]:
            result = _run_single_model(img, config)
            if result["success"]:
                results.append(result)
                total_weight += result["weight"]
                models_used.append(config["name"].split("/")[-1])
        
        if not results:
            return {
                "score": 0.5,
                "signal": "all models failed",
                "low_confidence": True,
                "error": "no_models_available"
            }
        
        # Smart fusion: boost confident predictions
        weights_normalized = [r["weight"] / total_weight for r in results]
        
        # Calculate confidence-weighted score
        # Give more weight to models that are confident (far from 0.5)
        confidence_weights = []
        for r in results:
            conf = abs(r["prob"] - 0.5) * 2  # 0 to 1 confidence
            confidence_weights.append(conf + 0.3)  # min 0.3 base weight
        
        # Combine base weights with confidence
        combined_weights = [
            w * c for w, c in zip(weights_normalized, confidence_weights)
        ]
        total_combined = sum(combined_weights)
        final_weights = [w / total_combined for w in combined_weights]
        
        ai_prob = sum(r["prob"] * w for r, w in zip(results, final_weights))
        
        # Majority voting boost: if most models agree strongly, boost confidence
        high_ai_count = sum(1 for r in results if r["prob"] > 0.65)
        high_real_count = sum(1 for r in results if r["prob"] < 0.35)
        
        if high_ai_count >= len(results) * 0.7:
            # Strong AI consensus - boost toward AI
            ai_prob = min(0.95, ai_prob * 1.15 + 0.05)
        elif high_real_count >= len(results) * 0.7:
            # Strong real consensus - boost toward real
            ai_prob = max(0.05, ai_prob * 0.85 - 0.05)
        
        variance = sum(w * (r["prob"] - ai_prob)**2 for r, w in zip(results, weights_normalized))
        disagreement = np.sqrt(variance)
        
        raw_entropy = -sum(p * np.log(p + 1e-12) for p in [ai_prob, 1 - ai_prob])
        norm_entropy = raw_entropy / np.log(2)
        
        low_confidence = norm_entropy > _ENTROPY_THRESHOLD or disagreement > 0.28
        
        if low_confidence:
            signal = "models disagree or uncertain"
        elif ai_prob > 0.85:
            signal = "strong AI generation indicators"
        elif ai_prob > 0.65:
            signal = "likely AI generated"
        elif ai_prob < 0.15:
            signal = "strong real photo indicators"
        elif ai_prob < 0.35:
            signal = "likely real photograph"
        else:
            signal = "inconclusive"
        
        return {
            "score": round(ai_prob, 4),
            "ai_probability": round(ai_prob, 4),
            "real_probability": round(1 - ai_prob, 4),
            "entropy": round(float(norm_entropy), 4),
            "disagreement": round(float(disagreement), 4),
            "low_confidence": bool(low_confidence),
            "signal": signal,
            "models_used": models_used,
            "ensemble_size": len(results)
        }
    
    except Exception as e:
        return {
            "score": 0.5,
            "signal": "detection failed",
            "low_confidence": True,
            "error": str(e)
        }
