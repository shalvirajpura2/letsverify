import numpy as np
from PIL import Image
import io

_ANALYSIS_SIZE = 512


def _compute_block_artifacts(gray):
    h, w = gray.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    gray = gray[:h8, :w8]
    
    h_edges = np.abs(np.diff(gray[:, 7::8], axis=1))
    v_edges = np.abs(np.diff(gray[7::8, :], axis=0))
    
    h_internal = np.abs(np.diff(gray[:, 3::8], axis=1))
    v_internal = np.abs(np.diff(gray[3::8, :], axis=0))
    
    block_edge_strength = np.mean(h_edges) + np.mean(v_edges)
    internal_edge_strength = np.mean(h_internal) + np.mean(v_internal)
    
    if internal_edge_strength < 1e-6:
        return 0.5, 0.5
    
    blocking_ratio = block_edge_strength / (internal_edge_strength + 1e-8)
    
    return blocking_ratio, block_edge_strength


def _dct_coefficient_analysis(gray):
    from scipy.fftpack import dct
    
    h, w = gray.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    gray = gray[:h8, :w8]
    
    dc_values = []
    ac_energy = []
    
    for i in range(0, h8, 8):
        for j in range(0, w8, 8):
            block = gray[i:i+8, j:j+8]
            dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
            dc_values.append(dct_block[0, 0])
            ac_energy.append(np.sum(np.abs(dct_block[1:, 1:])))
    
    dc_var = np.var(dc_values)
    ac_mean = np.mean(ac_energy)
    ac_var = np.var(ac_energy)
    
    return dc_var, ac_mean, ac_var


def _double_compression_detection(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    original_arr = np.array(img, dtype=np.float32)
    
    quality_levels = [65, 75, 85, 95]
    differences = []
    
    for q in quality_levels:
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=q)
        buffer.seek(0)
        recompressed = np.array(Image.open(buffer), dtype=np.float32)
        diff = np.mean(np.abs(original_arr - recompressed))
        differences.append(diff)
    
    diff_gradient = np.diff(differences)
    monotonic_score = np.sum(diff_gradient > 0) / len(diff_gradient)
    
    return differences, monotonic_score


def _quantization_table_estimation(gray):
    from scipy.fftpack import dct
    
    h, w = gray.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    gray = gray[:h8, :w8]
    
    coeff_histograms = [[[] for _ in range(8)] for _ in range(8)]
    
    for i in range(0, h8, 8):
        for j in range(0, w8, 8):
            block = gray[i:i+8, j:j+8]
            dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
            for u in range(8):
                for v in range(8):
                    coeff_histograms[u][v].append(dct_block[u, v])
    
    estimated_q = np.zeros((8, 8))
    for u in range(8):
        for v in range(8):
            coeffs = np.array(coeff_histograms[u][v])
            if len(coeffs) > 0 and np.std(coeffs) > 0:
                hist, bins = np.histogram(coeffs, bins=50)
                peak_spacing = np.diff(np.where(hist > np.max(hist) * 0.3)[0])
                if len(peak_spacing) > 0:
                    estimated_q[u, v] = np.median(peak_spacing)
    
    q_uniformity = np.std(estimated_q[1:, 1:]) / (np.mean(estimated_q[1:, 1:]) + 1e-8)
    
    return q_uniformity


def analyze_jpeg(image_bytes: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        fmt = img.format or "UNKNOWN"
        is_jpeg = fmt.upper() in ["JPEG", "JPG"]
        
        img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
        gray = np.array(img_resized.convert("L"), dtype=np.float32)
        
        blocking_ratio, block_strength = _compute_block_artifacts(gray)
        dc_var, ac_mean, ac_var = _dct_coefficient_analysis(gray)
        
        sub_scores = {}
        
        if is_jpeg:
            try:
                diff_list, monotonic = _double_compression_detection(image_bytes)
                
                if monotonic < 0.5:
                    sub_scores["double_compression"] = 0.70
                elif monotonic < 0.7:
                    sub_scores["double_compression"] = 0.50
                else:
                    sub_scores["double_compression"] = 0.30
            except:
                sub_scores["double_compression"] = 0.5
            
            if blocking_ratio < 0.8:
                sub_scores["blocking"] = 0.65
            elif blocking_ratio < 1.2:
                sub_scores["blocking"] = 0.45
            else:
                sub_scores["blocking"] = 0.30
        else:
            if block_strength < 2.0:
                sub_scores["smoothness"] = 0.70
            elif block_strength < 5.0:
                sub_scores["smoothness"] = 0.50
            else:
                sub_scores["smoothness"] = 0.30
        
        ac_cv = np.sqrt(ac_var) / (ac_mean + 1e-8)
        if ac_cv < 0.3:
            sub_scores["dct_uniformity"] = 0.70
        elif ac_cv < 0.6:
            sub_scores["dct_uniformity"] = 0.45
        else:
            sub_scores["dct_uniformity"] = 0.25
        
        score = np.mean(list(sub_scores.values()))
        
        if score > 0.60:
            signal = "compression artifacts suggest AI generation"
        elif score > 0.50:
            signal = "some unusual compression patterns"
        elif score < 0.35:
            signal = "natural compression characteristics"
        else:
            signal = "inconclusive compression analysis"
        
        return {
            "score": round(float(score), 4),
            "is_jpeg": is_jpeg,
            "blocking_ratio": round(float(blocking_ratio), 4),
            "dc_variance": round(float(dc_var), 4),
            "ac_uniformity": round(float(ac_cv), 4),
            "sub_scores": sub_scores,
            "signal": signal,
            "low_confidence": 0.4 < score < 0.6
        }
    
    except Exception as e:
        return {
            "score": 0.5,
            "signal": "JPEG analysis failed",
            "low_confidence": True,
            "error": str(e)
        }
