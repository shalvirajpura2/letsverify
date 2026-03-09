import numpy as np
from PIL import Image
import io
import cv2

_ANALYSIS_SIZE = 512


def analyze_edges(image_bytes: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        if img.width < 64 or img.height < 64:
            return {"score": 0.5, "signal": "image too small", "low_confidence": True}
        
        img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
        arr = np.array(img_resized, dtype=np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        
        sharpness_consistency = _analyze_sharpness_consistency(gray)
        
        edge_continuity = _analyze_edge_continuity(gray)
        
        gradient_coherence = _analyze_gradient_coherence(gray)
        
        boundary_quality = _analyze_boundary_quality(gray)
        
        local_contrast = _analyze_local_contrast(gray)
        
        edge_density_uniformity = _analyze_edge_density_uniformity(gray)
        
        sub_scores = {}
        
        if sharpness_consistency < 0.20:
            sub_scores["sharpness"] = 0.75
        elif sharpness_consistency < 0.35:
            sub_scores["sharpness"] = 0.52
        elif sharpness_consistency < 0.55:
            sub_scores["sharpness"] = 0.38
        else:
            sub_scores["sharpness"] = 0.22
        
        if edge_continuity < 0.35:
            sub_scores["continuity"] = 0.72
        elif edge_continuity < 0.50:
            sub_scores["continuity"] = 0.52
        elif edge_continuity < 0.68:
            sub_scores["continuity"] = 0.38
        else:
            sub_scores["continuity"] = 0.25
        
        if gradient_coherence < 0.75:
            sub_scores["gradient"] = 0.70
        elif gradient_coherence < 0.85:
            sub_scores["gradient"] = 0.48
        else:
            sub_scores["gradient"] = 0.28
        
        if boundary_quality < 0.30:
            sub_scores["boundary"] = 0.75
        elif boundary_quality < 0.50:
            sub_scores["boundary"] = 0.50
        elif boundary_quality < 0.70:
            sub_scores["boundary"] = 0.35
        else:
            sub_scores["boundary"] = 0.22
        
        if local_contrast < 0.25:
            sub_scores["local_contrast"] = 0.72
        elif local_contrast < 0.45:
            sub_scores["local_contrast"] = 0.50
        else:
            sub_scores["local_contrast"] = 0.28
        
        if edge_density_uniformity < 0.30:
            sub_scores["density_uniformity"] = 0.70
        elif edge_density_uniformity < 0.50:
            sub_scores["density_uniformity"] = 0.48
        else:
            sub_scores["density_uniformity"] = 0.28
        
        weights = {
            "sharpness": 0.20,
            "continuity": 0.18,
            "gradient": 0.16,
            "boundary": 0.18,
            "local_contrast": 0.14,
            "density_uniformity": 0.14,
        }
        final_score = sum(weights[k] * sub_scores[k] for k in weights)
        
        if final_score > 0.65:
            signal = "edge analysis strongly suggests AI generation"
        elif final_score > 0.52:
            signal = "some edge inconsistencies detected"
        elif final_score < 0.32:
            signal = "natural edge characteristics"
        elif final_score < 0.42:
            signal = "edges suggest authentic photograph"
        else:
            signal = "edge analysis inconclusive"
        
        return {
            "score": round(float(final_score), 4),
            "sharpness_consistency": round(float(sharpness_consistency), 3),
            "edge_continuity": round(float(edge_continuity), 3),
            "gradient_coherence": round(float(gradient_coherence), 3),
            "boundary_quality": round(float(boundary_quality), 3),
            "local_contrast": round(float(local_contrast), 3),
            "edge_density_uniformity": round(float(edge_density_uniformity), 3),
            "sub_scores": {k: round(v, 3) for k, v in sub_scores.items()},
            "signal": signal,
            "low_confidence": 0.4 < final_score < 0.6
        }
    
    except Exception as e:
        return {
            "score": 0.5,
            "signal": "edge analysis failed",
            "low_confidence": True,
            "error": str(e)
        }


def _analyze_sharpness_consistency(gray):
    h, w = gray.shape
    block_size = 64
    sharpness_values = []
    
    for i in range(0, h - block_size, block_size // 2):
        for j in range(0, w - block_size, block_size // 2):
            block = gray[i:i+block_size, j:j+block_size]
            laplacian = cv2.Laplacian(block, cv2.CV_64F)
            sharpness = np.var(laplacian)
            if sharpness > 10:
                sharpness_values.append(sharpness)
    
    if len(sharpness_values) < 4:
        return 0.5
    
    cv = np.std(sharpness_values) / (np.mean(sharpness_values) + 1e-8)
    return float(cv)


def _analyze_edge_continuity(gray):
    edges = cv2.Canny(gray, 50, 150)
    
    if np.sum(edges > 0) < 100:
        return 0.5
    
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    
    continuity = np.sum(edges > 0) / (np.sum(dilated > 0) + 1e-8)
    return float(continuity)


def _analyze_gradient_coherence(gray):
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    angle = np.arctan2(sobely, sobelx)
    
    threshold = np.percentile(magnitude, 70)
    strong_mask = magnitude > threshold
    
    if not np.any(strong_mask):
        return 0.5
    
    strong_angles = angle[strong_mask]
    
    hist, _ = np.histogram(strong_angles, bins=36, range=(-np.pi, np.pi))
    hist = hist.astype(float) / (hist.sum() + 1e-8)
    
    entropy = -np.sum(hist * np.log(hist + 1e-12))
    max_entropy = np.log(36)
    
    coherence = 1 - (entropy / max_entropy)
    return float(coherence)


def _analyze_boundary_quality(gray):
    edges = cv2.Canny(gray, 30, 100)
    
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) < 3:
        return 0.5
    
    smoothness_scores = []
    for contour in contours[:50]:
        if len(contour) < 10:
            continue
        
        perimeter = cv2.arcLength(contour, True)
        area = cv2.contourArea(contour)
        
        if area > 100:
            circularity = 4 * np.pi * area / (perimeter**2 + 1e-8)
            smoothness_scores.append(circularity)
    
    if len(smoothness_scores) < 3:
        return 0.5
    
    avg_smoothness = np.mean(smoothness_scores)
    return float(avg_smoothness)


def _analyze_local_contrast(gray):
    h, w = gray.shape
    block_size = 32
    contrast_values = []
    
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            block = gray[i:i+block_size, j:j+block_size]
            local_contrast = np.std(block) / (np.mean(block) + 1e-8)
            contrast_values.append(local_contrast)
    
    if len(contrast_values) < 4:
        return 0.5
    
    cv = np.std(contrast_values) / (np.mean(contrast_values) + 1e-8)
    return float(cv)


def _analyze_edge_density_uniformity(gray):
    edges = cv2.Canny(gray, 50, 150)
    
    h, w = edges.shape
    block_size = 64
    density_values = []
    
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            block = edges[i:i+block_size, j:j+block_size]
            density = np.sum(block > 0) / (block_size * block_size)
            density_values.append(density)
    
    if len(density_values) < 4:
        return 0.5
    
    cv = np.std(density_values) / (np.mean(density_values) + 1e-8)
    return float(cv)
