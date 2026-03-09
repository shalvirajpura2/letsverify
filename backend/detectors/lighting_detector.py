import numpy as np
from PIL import Image
import io
import cv2

_ANALYSIS_SIZE = 512


def analyze_lighting(image_bytes: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        if img.width < 64 or img.height < 64:
            return {"score": 0.5, "signal": "image too small", "low_confidence": True}
        
        img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
        arr = np.array(img_resized, dtype=np.float32)
        gray = arr.mean(axis=2)
        
        light_direction_consistency = _analyze_light_direction(gray)
        
        shadow_consistency = _analyze_shadow_consistency(gray)
        
        highlight_analysis = _analyze_highlights(arr)
        
        illumination_gradient = _analyze_illumination_gradient(gray)
        
        specular_consistency = _analyze_specular_consistency(arr)
        
        brightness_coherence = _analyze_brightness_coherence(gray)
        
        sub_scores = {}
        
        if light_direction_consistency < 0.4:
            sub_scores["light_direction"] = 0.75
        elif light_direction_consistency < 0.6:
            sub_scores["light_direction"] = 0.52
        elif light_direction_consistency < 0.75:
            sub_scores["light_direction"] = 0.38
        else:
            sub_scores["light_direction"] = 0.22
        
        if shadow_consistency < 0.4:
            sub_scores["shadow"] = 0.72
        elif shadow_consistency < 0.6:
            sub_scores["shadow"] = 0.50
        elif shadow_consistency < 0.75:
            sub_scores["shadow"] = 0.35
        else:
            sub_scores["shadow"] = 0.22
        
        if highlight_analysis["consistency"] < 0.5:
            sub_scores["highlight"] = 0.70
        elif highlight_analysis["consistency"] < 0.7:
            sub_scores["highlight"] = 0.48
        else:
            sub_scores["highlight"] = 0.28
        
        if illumination_gradient < 0.3:
            sub_scores["illumination"] = 0.72
        elif illumination_gradient < 0.5:
            sub_scores["illumination"] = 0.50
        elif illumination_gradient < 0.7:
            sub_scores["illumination"] = 0.35
        else:
            sub_scores["illumination"] = 0.22
        
        if specular_consistency < 0.4:
            sub_scores["specular"] = 0.72
        elif specular_consistency < 0.6:
            sub_scores["specular"] = 0.50
        else:
            sub_scores["specular"] = 0.28
        
        if brightness_coherence < 0.5:
            sub_scores["brightness"] = 0.68
        elif brightness_coherence < 0.7:
            sub_scores["brightness"] = 0.48
        else:
            sub_scores["brightness"] = 0.28
        
        weights = {
            "light_direction": 0.20,
            "shadow": 0.20,
            "highlight": 0.15,
            "illumination": 0.18,
            "specular": 0.12,
            "brightness": 0.15,
        }
        final_score = sum(weights[k] * sub_scores[k] for k in weights)
        
        if final_score > 0.65:
            signal = "lighting analysis strongly suggests AI generation"
        elif final_score > 0.52:
            signal = "some lighting inconsistencies detected"
        elif final_score < 0.32:
            signal = "natural lighting characteristics"
        elif final_score < 0.42:
            signal = "lighting suggests real photograph"
        else:
            signal = "lighting analysis inconclusive"
        
        return {
            "score": round(float(final_score), 4),
            "light_direction_consistency": round(float(light_direction_consistency), 3),
            "shadow_consistency": round(float(shadow_consistency), 3),
            "highlight_consistency": round(float(highlight_analysis["consistency"]), 3),
            "illumination_gradient": round(float(illumination_gradient), 3),
            "specular_consistency": round(float(specular_consistency), 3),
            "brightness_coherence": round(float(brightness_coherence), 3),
            "sub_scores": {k: round(v, 3) for k, v in sub_scores.items()},
            "signal": signal,
            "low_confidence": 0.4 < final_score < 0.6
        }
    
    except Exception as e:
        return {
            "score": 0.5,
            "signal": "lighting analysis failed",
            "low_confidence": True,
            "error": str(e)
        }


def _analyze_light_direction(gray):
    h, w = gray.shape
    
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    angle = np.arctan2(sobely, sobelx)
    
    threshold = np.percentile(magnitude, 80)
    strong_mask = magnitude > threshold
    
    if not np.any(strong_mask):
        return 0.5
    
    strong_angles = angle[strong_mask]
    
    mean_angle = np.mean(strong_angles)
    angle_std = np.std(strong_angles)
    
    consistency = 1 - np.clip(angle_std / np.pi, 0, 1)
    return float(consistency)


def _analyze_shadow_consistency(gray):
    shadow_threshold = np.percentile(gray, 15)
    shadow_mask = gray < shadow_threshold
    
    if np.sum(shadow_mask) < 100:
        return 0.5
    
    y_coords, x_coords = np.where(shadow_mask)
    
    if len(x_coords) < 10:
        return 0.5
    
    A = np.column_stack([x_coords, np.ones_like(x_coords)])
    result = np.linalg.lstsq(A, y_coords, rcond=None)
    residuals = y_coords - A @ result[0]
    
    fit_quality = 1 - np.clip(np.std(residuals) / 100, 0, 1)
    return float(fit_quality)


def _analyze_highlights(arr):
    gray = arr.mean(axis=2)
    
    highlight_threshold = np.percentile(gray, 95)
    highlight_mask = gray > highlight_threshold
    
    if np.sum(highlight_mask) < 50:
        return {"consistency": 0.5}
    
    r_highlight = arr[:,:,0][highlight_mask]
    g_highlight = arr[:,:,1][highlight_mask]
    b_highlight = arr[:,:,2][highlight_mask]
    
    color_std = np.std([np.std(r_highlight), np.std(g_highlight), np.std(b_highlight)])
    
    consistency = 1 - np.clip(color_std / 30, 0, 1)
    return {"consistency": float(consistency)}


def _analyze_illumination_gradient(gray):
    h, w = gray.shape
    block_size = 64
    
    block_means = []
    block_positions = []
    
    for i in range(0, h - block_size, block_size // 2):
        for j in range(0, w - block_size, block_size // 2):
            block = gray[i:i+block_size, j:j+block_size]
            block_means.append(np.mean(block))
            block_positions.append((i + block_size/2, j + block_size/2))
    
    if len(block_means) < 4:
        return 0.5
    
    block_means = np.array(block_means)
    positions = np.array(block_positions)
    
    A = np.column_stack([positions[:, 0], positions[:, 1], np.ones(len(positions))])
    result = np.linalg.lstsq(A, block_means, rcond=None)
    
    predicted = A @ result[0]
    residuals = block_means - predicted
    
    fit_quality = 1 - np.clip(np.std(residuals) / np.std(block_means), 0, 1)
    return float(fit_quality)


def _analyze_specular_consistency(arr):
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    
    max_channel = np.maximum(np.maximum(r, g), b)
    min_channel = np.minimum(np.minimum(r, g), b)
    
    high_sat_mask = (max_channel - min_channel) > 50
    high_bright_mask = max_channel > 200
    
    specular_mask = high_bright_mask & ~high_sat_mask
    
    if np.sum(specular_mask) < 30:
        return 0.5
    
    spec_r = r[specular_mask]
    spec_g = g[specular_mask]
    spec_b = b[specular_mask]
    
    color_balance = np.std([np.mean(spec_r), np.mean(spec_g), np.mean(spec_b)])
    
    consistency = 1 - np.clip(color_balance / 20, 0, 1)
    return float(consistency)


def _analyze_brightness_coherence(gray):
    h, w = gray.shape
    
    quadrants = [
        gray[:h//2, :w//2],
        gray[:h//2, w//2:],
        gray[h//2:, :w//2],
        gray[h//2:, w//2:]
    ]
    
    means = [np.mean(q) for q in quadrants]
    stds = [np.std(q) for q in quadrants]
    
    means_var = np.std(means) / (np.mean(means) + 1e-8)
    
    gradual = all(abs(means[i] - means[j]) < 50 for i in range(4) for j in range(i+1, 4))
    
    coherence = 1 - np.clip(means_var, 0, 1)
    
    if gradual:
        coherence = min(coherence + 0.2, 1.0)
    
    return float(coherence)
