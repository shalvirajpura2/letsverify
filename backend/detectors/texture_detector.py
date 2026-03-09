import numpy as np
from PIL import Image
import io
from scipy import signal as sp_signal

_ANALYSIS_SIZE = 512


def analyze_texture(image_bytes: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        if img.width < 64 or img.height < 64:
            return {"score": 0.5, "signal": "image too small", "low_confidence": True}
        
        img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
        arr = np.array(img_resized, dtype=np.float32)
        gray = arr.mean(axis=2)
        
        autocorr_score = _analyze_autocorrelation(gray)
        
        lbp_uniformity = _analyze_lbp_patterns(gray)
        
        patch_similarity = _analyze_patch_similarity(gray)
        
        texture_entropy = _analyze_texture_entropy(gray)
        
        periodicity = _detect_periodicity(gray)
        
        pattern_repetition = _detect_pattern_repetition(arr)
        
        sub_scores = {}
        
        if autocorr_score > 0.5:
            sub_scores["autocorrelation"] = 0.78
        elif autocorr_score > 0.3:
            sub_scores["autocorrelation"] = 0.55
        elif autocorr_score > 0.15:
            sub_scores["autocorrelation"] = 0.38
        else:
            sub_scores["autocorrelation"] = 0.22
        
        if lbp_uniformity < 0.3:
            sub_scores["lbp_uniformity"] = 0.75
        elif lbp_uniformity < 0.5:
            sub_scores["lbp_uniformity"] = 0.52
        elif lbp_uniformity < 0.7:
            sub_scores["lbp_uniformity"] = 0.38
        else:
            sub_scores["lbp_uniformity"] = 0.22
        
        if patch_similarity > 0.85:
            sub_scores["patch_similarity"] = 0.80
        elif patch_similarity > 0.70:
            sub_scores["patch_similarity"] = 0.55
        elif patch_similarity > 0.55:
            sub_scores["patch_similarity"] = 0.38
        else:
            sub_scores["patch_similarity"] = 0.22
        
        if texture_entropy < 4.0:
            sub_scores["entropy"] = 0.72
        elif texture_entropy < 5.5:
            sub_scores["entropy"] = 0.50
        elif texture_entropy < 6.5:
            sub_scores["entropy"] = 0.35
        else:
            sub_scores["entropy"] = 0.22
        
        if periodicity > 0.4:
            sub_scores["periodicity"] = 0.78
        elif periodicity > 0.25:
            sub_scores["periodicity"] = 0.52
        elif periodicity > 0.12:
            sub_scores["periodicity"] = 0.38
        else:
            sub_scores["periodicity"] = 0.22
        
        if pattern_repetition > 0.6:
            sub_scores["repetition"] = 0.80
        elif pattern_repetition > 0.4:
            sub_scores["repetition"] = 0.55
        elif pattern_repetition > 0.2:
            sub_scores["repetition"] = 0.38
        else:
            sub_scores["repetition"] = 0.22
        
        weights = {
            "autocorrelation": 0.18,
            "lbp_uniformity": 0.15,
            "patch_similarity": 0.20,
            "entropy": 0.15,
            "periodicity": 0.17,
            "repetition": 0.15,
        }
        final_score = sum(weights[k] * sub_scores[k] for k in weights)
        
        if final_score > 0.65:
            signal = "texture analysis strongly suggests AI generation"
        elif final_score > 0.52:
            signal = "some texture repetition patterns detected"
        elif final_score < 0.32:
            signal = "natural texture variation"
        elif final_score < 0.42:
            signal = "textures suggest real photograph"
        else:
            signal = "texture analysis inconclusive"
        
        return {
            "score": round(float(final_score), 4),
            "autocorrelation_score": round(float(autocorr_score), 3),
            "lbp_uniformity": round(float(lbp_uniformity), 3),
            "patch_similarity": round(float(patch_similarity), 3),
            "texture_entropy": round(float(texture_entropy), 3),
            "periodicity": round(float(periodicity), 3),
            "pattern_repetition": round(float(pattern_repetition), 3),
            "sub_scores": {k: round(v, 3) for k, v in sub_scores.items()},
            "signal": signal,
            "low_confidence": 0.4 < final_score < 0.6
        }
    
    except Exception as e:
        return {
            "score": 0.5,
            "signal": "texture analysis failed",
            "low_confidence": True,
            "error": str(e)
        }


def _analyze_autocorrelation(gray):
    h, w = gray.shape
    
    normalized = (gray - np.mean(gray)) / (np.std(gray) + 1e-8)
    
    autocorr = sp_signal.correlate2d(normalized, normalized, mode='same')
    autocorr = autocorr / autocorr.max()
    
    cy, cx = h // 2, w // 2
    
    offsets = [(32, 0), (0, 32), (64, 0), (0, 64), (32, 32), (64, 64)]
    high_corr_count = 0
    
    for dy, dx in offsets:
        if cy + dy < h and cx + dx < w:
            corr_val = autocorr[cy + dy, cx + dx]
            if corr_val > 0.3:
                high_corr_count += 1
    
    return float(high_corr_count / len(offsets))


def _analyze_lbp_patterns(gray):
    h, w = gray.shape
    lbp = np.zeros((h-2, w-2), dtype=np.uint8)
    
    for i in range(1, h-1):
        for j in range(1, w-1):
            center = gray[i, j]
            pattern = 0
            pattern |= (1 << 7) if gray[i-1, j-1] >= center else 0
            pattern |= (1 << 6) if gray[i-1, j] >= center else 0
            pattern |= (1 << 5) if gray[i-1, j+1] >= center else 0
            pattern |= (1 << 4) if gray[i, j+1] >= center else 0
            pattern |= (1 << 3) if gray[i+1, j+1] >= center else 0
            pattern |= (1 << 2) if gray[i+1, j] >= center else 0
            pattern |= (1 << 1) if gray[i+1, j-1] >= center else 0
            pattern |= (1 << 0) if gray[i, j-1] >= center else 0
            lbp[i-1, j-1] = pattern
    
    hist, _ = np.histogram(lbp.flatten(), bins=256, range=(0, 256))
    hist = hist.astype(float) / (hist.sum() + 1e-8)
    
    entropy = -np.sum(hist * np.log(hist + 1e-12))
    max_entropy = np.log(256)
    
    uniformity = 1 - (entropy / max_entropy)
    return float(uniformity)


def _analyze_patch_similarity(gray):
    h, w = gray.shape
    patch_size = 32
    stride = 48
    
    patches = []
    for i in range(0, h - patch_size, stride):
        for j in range(0, w - patch_size, stride):
            patch = gray[i:i+patch_size, j:j+patch_size]
            patches.append(patch.flatten())
    
    if len(patches) < 4:
        return 0.5
    
    patches = np.array(patches)
    
    n = len(patches)
    similarities = []
    
    for i in range(min(n, 20)):
        for j in range(i+1, min(n, 20)):
            corr = np.corrcoef(patches[i], patches[j])[0, 1]
            if not np.isnan(corr):
                similarities.append(abs(corr))
    
    if len(similarities) < 3:
        return 0.5
    
    top_similarities = sorted(similarities, reverse=True)[:10]
    return float(np.mean(top_similarities))


def _analyze_texture_entropy(gray):
    from scipy.ndimage import laplace
    
    texture = laplace(gray)
    
    hist, _ = np.histogram(texture.flatten(), bins=100)
    hist = hist.astype(float) / (hist.sum() + 1e-8)
    
    entropy = -np.sum(hist * np.log(hist + 1e-12))
    return float(entropy)


def _detect_periodicity(gray):
    fft = np.fft.fft2(gray)
    power = np.abs(np.fft.fftshift(fft))**2
    
    h, w = power.shape
    cy, cx = h // 2, w // 2
    
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx)**2 + (y - cy)**2)
    
    mid_ring = (dist > 20) & (dist < 100)
    ring_power = power[mid_ring]
    
    mean_power = np.mean(ring_power)
    std_power = np.std(ring_power)
    
    z_scores = (ring_power - mean_power) / (std_power + 1e-8)
    peak_fraction = np.mean(z_scores > 2.5)
    
    return float(peak_fraction * 5)


def _detect_pattern_repetition(arr):
    h, w, c = arr.shape
    block_size = 48
    
    blocks = []
    positions = []
    
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            block = arr[i:i+block_size, j:j+block_size, :].copy()
            blocks.append(block.flatten())
            positions.append((i, j))
    
    if len(blocks) < 4:
        return 0.0
    
    blocks = np.array(blocks)
    
    high_similarity_count = 0
    comparisons = 0
    
    for i in range(min(len(blocks), 15)):
        for j in range(i+1, min(len(blocks), 15)):
            pi, pj = positions[i], positions[j]
            distance = np.sqrt((pi[0]-pj[0])**2 + (pi[1]-pj[1])**2)
            
            if distance > block_size * 1.5:
                diff = np.mean(np.abs(blocks[i].astype(float) - blocks[j].astype(float)))
                if diff < 15:
                    high_similarity_count += 1
                comparisons += 1
    
    if comparisons == 0:
        return 0.0
    
    return float(high_similarity_count / comparisons)
