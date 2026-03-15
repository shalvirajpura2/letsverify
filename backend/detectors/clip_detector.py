import numpy as np
from PIL import Image
import io
import os

_clip_model = None
_clip_processor = None
_device = None

_ANALYSIS_SIZE = 224
_CONSISTENCY_CROP_COUNT = max(1, int(os.getenv("LETSVERIFY_CLIP_CROP_COUNT", "3")))


def _load_clip():
    global _clip_model, _clip_processor, _device
    if _clip_model is None:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        model_name = "openai/clip-vit-base-patch32"
        
        _clip_processor = CLIPProcessor.from_pretrained(model_name)
        _clip_model = CLIPModel.from_pretrained(model_name)
        _clip_model.to(_device)
        _clip_model.eval()
    
    return _clip_model, _clip_processor, _device


def preload_clip_model() -> dict:
    model, _, device = _load_clip()
    return {
        "loaded": model is not None,
        "device": device,
    }


def _get_embedding(img):
    import torch
    model, processor, device = _load_clip()
    
    inputs = processor(images=img, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        features = model.get_image_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
    
    return features.cpu().numpy().flatten()


def _compute_texture_uniformity(arr):
    from scipy.ndimage import laplace
    lap = laplace(arr)
    blocks = []
    h, w = arr.shape
    block_size = 32
    
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            block = lap[i:i+block_size, j:j+block_size]
            blocks.append(np.std(block))
    
    if not blocks:
        return 0.5
    
    cv = np.std(blocks) / (np.mean(blocks) + 1e-8)
    return cv


def _analyze_semantic_consistency(img):
    w, h = img.size
    crop_candidates = [
        img,
        img.crop((w//4, h//4, 3*w//4, 3*h//4)),
        img.crop((0, 0, w//2, h//2)),
        img.crop((w//2, h//2, w, h)),
        img.crop((w//2, 0, w, h//2)),
        img.crop((0, h//2, w//2, h)),
    ]
    crops = crop_candidates[:_CONSISTENCY_CROP_COUNT]
    
    embeddings = []
    for crop in crops:
        crop_resized = crop.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
        emb = _get_embedding(crop_resized)
        embeddings.append(emb)
    
    full_emb = embeddings[0]
    similarities = []
    for emb in embeddings[1:]:
        sim = np.dot(full_emb, emb)
        similarities.append(sim)
    
    consistency = np.mean(similarities)
    variance = np.std(similarities)
    
    return consistency, variance


def analyze_clip(image_bytes: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        if img.width < 64 or img.height < 64:
            return {"score": 0.5, "signal": "image too small", "low_confidence": True}
        
        img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
        gray = np.array(img_resized.convert("L"), dtype=np.float32)
        
        embedding = _get_embedding(img_resized)
        
        texture_cv = _compute_texture_uniformity(gray)
        
        consistency, variance = _analyze_semantic_consistency(img)
        
        sub_scores = {}
        
        if texture_cv < 0.3:
            sub_scores["texture"] = 0.75
        elif texture_cv < 0.5:
            sub_scores["texture"] = 0.55
        elif texture_cv < 0.8:
            sub_scores["texture"] = 0.40
        else:
            sub_scores["texture"] = 0.25
        
        if variance > 0.15:
            sub_scores["consistency"] = 0.70
        elif variance > 0.08:
            sub_scores["consistency"] = 0.50
        else:
            sub_scores["consistency"] = 0.30
        
        emb_norm = np.linalg.norm(embedding)
        emb_entropy = -np.sum(np.abs(embedding) * np.log(np.abs(embedding) + 1e-10))
        
        if emb_entropy < 50:
            sub_scores["embedding"] = 0.65
        elif emb_entropy < 80:
            sub_scores["embedding"] = 0.45
        else:
            sub_scores["embedding"] = 0.35
        
        score = np.mean(list(sub_scores.values()))
        
        if score > 0.65:
            signal = "CLIP analysis suggests AI patterns"
        elif score > 0.55:
            signal = "some AI-like characteristics"
        elif score < 0.35:
            signal = "natural image characteristics"
        else:
            signal = "inconclusive CLIP analysis"
        
        return {
            "score": round(float(score), 4),
            "texture_uniformity": round(float(texture_cv), 4),
            "semantic_consistency": round(float(consistency), 4),
            "semantic_variance": round(float(variance), 4),
            "sub_scores": sub_scores,
            "signal": signal,
            "low_confidence": 0.4 < score < 0.6
        }
    
    except Exception as e:
        return {
            "score": 0.5,
            "signal": "CLIP analysis failed",
            "low_confidence": True,
            "error": str(e)
        }
