import numpy as np
from PIL import Image
import io

_ANALYSIS_SIZE = 512
_ELA_QUALITY = 90


def analyze_ela(image_bytes: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        if img.width < 64 or img.height < 64:
            return {"score": 0.5, "signal": "image too small", "low_confidence": True}
        
        img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
        original = np.array(img_resized, dtype=np.float32)
        
        buffer = io.BytesIO()
        img_resized.save(buffer, format='JPEG', quality=_ELA_QUALITY)
        buffer.seek(0)
        recompressed = np.array(Image.open(buffer), dtype=np.float32)
        
        ela_map = np.abs(original - recompressed)
        ela_gray = ela_map.mean(axis=2)
        
        ela_mean = np.mean(ela_gray)
        ela_std = np.std(ela_gray)
        ela_max = np.max(ela_gray)
        
        ela_scaled = (ela_gray / (ela_max + 1e-8)) * 255
        ela_cv = ela_std / (ela_mean + 1e-8)
        
        block_uniformity = _compute_block_uniformity(ela_gray)
        
        edge_ela_ratio = _compute_edge_ela_ratio(original, ela_gray)
        
        gradient_consistency = _compute_gradient_consistency(ela_gray)
        
        multi_scale_variance = _multi_scale_ela(img_resized)
        
        sub_scores = {}
        
        if ela_cv < 0.8:
            sub_scores["uniformity"] = 0.75
        elif ela_cv < 1.2:
            sub_scores["uniformity"] = 0.55
        elif ela_cv < 1.8:
            sub_scores["uniformity"] = 0.38
        else:
            sub_scores["uniformity"] = 0.22
        
        if block_uniformity < 0.25:
            sub_scores["block_uniformity"] = 0.78
        elif block_uniformity < 0.45:
            sub_scores["block_uniformity"] = 0.55
        elif block_uniformity < 0.70:
            sub_scores["block_uniformity"] = 0.38
        else:
            sub_scores["block_uniformity"] = 0.22
        
        if edge_ela_ratio < 0.6:
            sub_scores["edge_consistency"] = 0.72
        elif edge_ela_ratio < 1.0:
            sub_scores["edge_consistency"] = 0.50
        elif edge_ela_ratio < 1.5:
            sub_scores["edge_consistency"] = 0.35
        else:
            sub_scores["edge_consistency"] = 0.22
        
        if gradient_consistency < 0.4:
            sub_scores["gradient"] = 0.75
        elif gradient_consistency < 0.7:
            sub_scores["gradient"] = 0.52
        else:
            sub_scores["gradient"] = 0.28
        
        if multi_scale_variance > 0.6:
            sub_scores["multi_scale"] = 0.72
        elif multi_scale_variance > 0.35:
            sub_scores["multi_scale"] = 0.50
        else:
            sub_scores["multi_scale"] = 0.30
        
        weights = {
            "uniformity": 0.22,
            "block_uniformity": 0.25,
            "edge_consistency": 0.20,
            "gradient": 0.18,
            "multi_scale": 0.15,
        }
        final_score = sum(weights[k] * sub_scores[k] for k in weights)
        
        if final_score > 0.65:
            signal = "ELA patterns strongly suggest AI generation"
        elif final_score > 0.52:
            signal = "ELA shows some AI indicators"
        elif final_score < 0.32:
            signal = "ELA consistent with real photograph"
        elif final_score < 0.42:
            signal = "ELA suggests likely real image"
        else:
            signal = "ELA analysis inconclusive"
        
        return {
            "score": round(float(final_score), 4),
            "ela_mean": round(float(ela_mean), 3),
            "ela_std": round(float(ela_std), 3),
            "ela_cv": round(float(ela_cv), 3),
            "block_uniformity": round(float(block_uniformity), 3),
            "edge_ela_ratio": round(float(edge_ela_ratio), 3),
            "gradient_consistency": round(float(gradient_consistency), 3),
            "multi_scale_variance": round(float(multi_scale_variance), 3),
            "sub_scores": {k: round(v, 3) for k, v in sub_scores.items()},
            "signal": signal,
            "low_confidence": 0.4 < final_score < 0.6
        }
    
    except Exception as e:
        return {
            "score": 0.5,
            "signal": "ELA analysis failed",
            "low_confidence": True,
            "error": str(e)
        }


def _compute_block_uniformity(ela_gray):
    h, w = ela_gray.shape
    block_size = 64
    block_means = []
    
    for i in range(0, h - block_size, block_size // 2):
        for j in range(0, w - block_size, block_size // 2):
            block = ela_gray[i:i+block_size, j:j+block_size]
            block_means.append(np.mean(block))
    
    if len(block_means) < 4:
        return 0.5
    
    cv = np.std(block_means) / (np.mean(block_means) + 1e-8)
    return float(cv)


def _compute_edge_ela_ratio(original, ela_gray):
    from scipy.ndimage import sobel
    
    gray_original = original.mean(axis=2)
    edge_x = sobel(gray_original, axis=0)
    edge_y = sobel(gray_original, axis=1)
    edge_mag = np.sqrt(edge_x**2 + edge_y**2)
    
    edge_threshold = np.percentile(edge_mag, 75)
    edge_mask = edge_mag > edge_threshold
    non_edge_mask = ~edge_mask
    
    if not np.any(edge_mask) or not np.any(non_edge_mask):
        return 1.0
    
    edge_ela = np.mean(ela_gray[edge_mask])
    non_edge_ela = np.mean(ela_gray[non_edge_mask])
    
    return float(edge_ela / (non_edge_ela + 1e-8))


def _compute_gradient_consistency(ela_gray):
    gx = np.diff(ela_gray, axis=1)
    gy = np.diff(ela_gray, axis=0)
    
    grad_var = np.var(gx) + np.var(gy)
    grad_mean = np.mean(np.abs(gx)) + np.mean(np.abs(gy))
    
    consistency = grad_var / (grad_mean**2 + 1e-8)
    return float(np.clip(consistency, 0, 2))


def _multi_scale_ela(img):
    scales = [256, 384, 512]
    ela_means = []
    
    for scale in scales:
        resized = img.resize((scale, scale), Image.LANCZOS)
        original = np.array(resized, dtype=np.float32)
        
        buffer = io.BytesIO()
        resized.save(buffer, format='JPEG', quality=_ELA_QUALITY)
        buffer.seek(0)
        recompressed = np.array(Image.open(buffer), dtype=np.float32)
        
        ela = np.abs(original - recompressed)
        ela_means.append(np.mean(ela))
    
    if len(ela_means) < 2:
        return 0.5
    
    variance = np.std(ela_means) / (np.mean(ela_means) + 1e-8)
    return float(variance)
