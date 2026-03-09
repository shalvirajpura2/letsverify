import numpy as np
from PIL import Image
import io

_ANALYSIS_SIZE = 512


def analyze_color(image_bytes: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        if img.width < 64 or img.height < 64:
            return {"score": 0.5, "signal": "image too small", "low_confidence": True}
        
        img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
        arr = np.array(img_resized, dtype=np.float32)
        
        r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
        
        hist_smoothness = _analyze_histogram_smoothness(r, g, b)
        
        saturation_analysis = _analyze_saturation(arr)
        
        color_coherence = _analyze_color_coherence(r, g, b)
        
        gradient_naturalness = _analyze_color_gradients(arr)
        
        channel_correlation = _analyze_channel_correlation(r, g, b)
        
        hsv_analysis = _analyze_hsv_distribution(arr)
        
        sub_scores = {}
        
        if hist_smoothness < 0.15:
            sub_scores["histogram"] = 0.75
        elif hist_smoothness < 0.25:
            sub_scores["histogram"] = 0.55
        elif hist_smoothness < 0.40:
            sub_scores["histogram"] = 0.38
        else:
            sub_scores["histogram"] = 0.22
        
        if saturation_analysis["uniformity"] < 0.20:
            sub_scores["saturation"] = 0.78
        elif saturation_analysis["uniformity"] < 0.35:
            sub_scores["saturation"] = 0.55
        elif saturation_analysis["uniformity"] < 0.55:
            sub_scores["saturation"] = 0.38
        else:
            sub_scores["saturation"] = 0.22
        
        if color_coherence < 0.85:
            sub_scores["coherence"] = 0.70
        elif color_coherence < 0.92:
            sub_scores["coherence"] = 0.50
        else:
            sub_scores["coherence"] = 0.30
        
        if gradient_naturalness < 0.3:
            sub_scores["gradient"] = 0.75
        elif gradient_naturalness < 0.5:
            sub_scores["gradient"] = 0.52
        elif gradient_naturalness < 0.7:
            sub_scores["gradient"] = 0.35
        else:
            sub_scores["gradient"] = 0.22
        
        if channel_correlation < 0.70:
            sub_scores["channel_corr"] = 0.72
        elif channel_correlation < 0.82:
            sub_scores["channel_corr"] = 0.50
        else:
            sub_scores["channel_corr"] = 0.28
        
        if hsv_analysis["hue_entropy"] < 3.5:
            sub_scores["hue_diversity"] = 0.70
        elif hsv_analysis["hue_entropy"] < 4.5:
            sub_scores["hue_diversity"] = 0.48
        else:
            sub_scores["hue_diversity"] = 0.28
        
        weights = {
            "histogram": 0.18,
            "saturation": 0.20,
            "coherence": 0.15,
            "gradient": 0.18,
            "channel_corr": 0.15,
            "hue_diversity": 0.14,
        }
        final_score = sum(weights[k] * sub_scores[k] for k in weights)
        
        if final_score > 0.65:
            signal = "color analysis strongly suggests AI generation"
        elif final_score > 0.52:
            signal = "some unnatural color patterns detected"
        elif final_score < 0.32:
            signal = "natural color distribution"
        elif final_score < 0.42:
            signal = "colors suggest real photograph"
        else:
            signal = "color analysis inconclusive"
        
        return {
            "score": round(float(final_score), 4),
            "histogram_smoothness": round(float(hist_smoothness), 3),
            "saturation_uniformity": round(float(saturation_analysis["uniformity"]), 3),
            "saturation_mean": round(float(saturation_analysis["mean"]), 3),
            "color_coherence": round(float(color_coherence), 3),
            "gradient_naturalness": round(float(gradient_naturalness), 3),
            "channel_correlation": round(float(channel_correlation), 3),
            "hue_entropy": round(float(hsv_analysis["hue_entropy"]), 3),
            "sub_scores": {k: round(v, 3) for k, v in sub_scores.items()},
            "signal": signal,
            "low_confidence": 0.4 < final_score < 0.6
        }
    
    except Exception as e:
        return {
            "score": 0.5,
            "signal": "color analysis failed",
            "low_confidence": True,
            "error": str(e)
        }


def _analyze_histogram_smoothness(r, g, b):
    smoothness_scores = []
    
    for channel in [r, g, b]:
        hist, _ = np.histogram(channel.flatten(), bins=256, range=(0, 256))
        hist = hist.astype(float) / (hist.sum() + 1e-8)
        
        hist_diff = np.abs(np.diff(hist))
        smoothness = np.std(hist_diff)
        smoothness_scores.append(smoothness)
    
    return float(np.mean(smoothness_scores))


def _analyze_saturation(arr):
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    
    max_rgb = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    
    saturation = (max_rgb - min_rgb) / (max_rgb + 1e-8)
    
    sat_mean = np.mean(saturation)
    sat_std = np.std(saturation)
    
    block_size = 64
    h, w = saturation.shape
    block_sats = []
    
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            block = saturation[i:i+block_size, j:j+block_size]
            block_sats.append(np.mean(block))
    
    uniformity = np.std(block_sats) / (np.mean(block_sats) + 1e-8) if block_sats else 0.5
    
    return {"mean": sat_mean, "std": sat_std, "uniformity": uniformity}


def _analyze_color_coherence(r, g, b):
    from scipy.ndimage import sobel
    
    edge_r = np.sqrt(sobel(r, axis=0)**2 + sobel(r, axis=1)**2)
    edge_g = np.sqrt(sobel(g, axis=0)**2 + sobel(g, axis=1)**2)
    edge_b = np.sqrt(sobel(b, axis=0)**2 + sobel(b, axis=1)**2)
    
    corr_rg = np.corrcoef(edge_r.flatten(), edge_g.flatten())[0, 1]
    corr_rb = np.corrcoef(edge_r.flatten(), edge_b.flatten())[0, 1]
    corr_gb = np.corrcoef(edge_g.flatten(), edge_b.flatten())[0, 1]
    
    coherence = (abs(corr_rg) + abs(corr_rb) + abs(corr_gb)) / 3
    return float(coherence)


def _analyze_color_gradients(arr):
    h, w, c = arr.shape
    
    gradient_x = np.diff(arr, axis=1)
    gradient_y = np.diff(arr, axis=0)
    
    grad_mag = np.sqrt(gradient_x[:, :, 0]**2 + gradient_x[:, :, 1]**2 + gradient_x[:, :, 2]**2)
    
    threshold = np.percentile(grad_mag, 90)
    strong_grads = grad_mag > threshold
    
    if not np.any(strong_grads):
        return 0.5
    
    grad_at_edges = gradient_x[:-1, :, :][strong_grads]
    
    r_grad = np.abs(grad_at_edges[:, 0])
    g_grad = np.abs(grad_at_edges[:, 1])
    b_grad = np.abs(grad_at_edges[:, 2])
    
    channel_balance = np.std([np.mean(r_grad), np.mean(g_grad), np.mean(b_grad)])
    channel_balance = channel_balance / (np.mean([np.mean(r_grad), np.mean(g_grad), np.mean(b_grad)]) + 1e-8)
    
    grad_smoothness = np.std(grad_mag) / (np.mean(grad_mag) + 1e-8)
    
    naturalness = (1 - channel_balance) * 0.5 + (1 - np.clip(grad_smoothness/2, 0, 1)) * 0.5
    return float(np.clip(naturalness, 0, 1))


def _analyze_channel_correlation(r, g, b):
    r_flat = r.flatten()
    g_flat = g.flatten()
    b_flat = b.flatten()
    
    corr_rg = np.corrcoef(r_flat, g_flat)[0, 1]
    corr_rb = np.corrcoef(r_flat, b_flat)[0, 1]
    corr_gb = np.corrcoef(g_flat, b_flat)[0, 1]
    
    avg_corr = (abs(corr_rg) + abs(corr_rb) + abs(corr_gb)) / 3
    return float(avg_corr)


def _analyze_hsv_distribution(arr):
    r, g, b = arr[:,:,0]/255, arr[:,:,1]/255, arr[:,:,2]/255
    
    max_rgb = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    delta = max_rgb - min_rgb
    
    hue = np.zeros_like(r)
    
    mask_r = (max_rgb == r) & (delta > 0)
    mask_g = (max_rgb == g) & (delta > 0)
    mask_b = (max_rgb == b) & (delta > 0)
    
    hue[mask_r] = 60 * (((g - b) / (delta + 1e-8)) % 6)[mask_r]
    hue[mask_g] = 60 * (((b - r) / (delta + 1e-8)) + 2)[mask_g]
    hue[mask_b] = 60 * (((r - g) / (delta + 1e-8)) + 4)[mask_b]
    
    hue_hist, _ = np.histogram(hue.flatten(), bins=36, range=(0, 360))
    hue_hist = hue_hist.astype(float) / (hue_hist.sum() + 1e-8)
    
    hue_entropy = -np.sum(hue_hist * np.log(hue_hist + 1e-12))
    
    return {"hue_entropy": hue_entropy}
