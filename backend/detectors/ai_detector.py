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

_TEMPERATURE = 1.5
_ENTROPY_THRESHOLD = 0.70
_MIN_SIZE = 64

_MODEL_CONFIGS = [
    {"name": "umm-maybe/AI-image-detector", "weight": 0.4, "ai_idx": 0},
    {"name": "Organika/sdxl-detector", "weight": 0.35, "ai_idx": 1},
    {"name": "Nahrawy/AIorNot", "weight": 0.25, "ai_idx": 1},
]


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
        
        for config in _MODEL_CONFIGS:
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
        
        weights_normalized = [r["weight"] / total_weight for r in results]
        ai_prob = sum(r["prob"] * w for r, w in zip(results, weights_normalized))
        
        variance = sum(w * (r["prob"] - ai_prob)**2 for r, w in zip(results, weights_normalized))
        disagreement = np.sqrt(variance)
        
        raw_entropy = -sum(p * np.log(p + 1e-12) for p in [ai_prob, 1 - ai_prob])
        norm_entropy = raw_entropy / np.log(2)
        
        low_confidence = norm_entropy > _ENTROPY_THRESHOLD or disagreement > 0.25
        
        if low_confidence:
            signal = "models disagree or uncertain"
        elif ai_prob > 0.80:
            signal = "strong AI generation indicators"
        elif ai_prob > 0.60:
            signal = "likely AI generated"
        elif ai_prob < 0.20:
            signal = "strong real photo indicators"
        elif ai_prob < 0.40:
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
