import numpy as np
from PIL import Image
from scipy.ndimage import laplace, uniform_filter, median_filter
import io


_ANALYSIS_SIZE = 512
_BLOCK_SIZE = 64


def analyze_noise(image_bytes: bytes) -> dict:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
    arr = np.array(img_resized, dtype=np.float32)

    gray = arr.mean(axis=2)

    lap = laplace(gray)
    lap_std = float(np.std(lap))

    lap_flat = lap.flatten()
    kurt = float(_kurtosis(lap_flat))

    block_variances = _compute_block_variances(gray, _BLOCK_SIZE)
    local_cv = float(np.std(block_variances) / (np.mean(block_variances) + 1e-8))

    smoothed = uniform_filter(gray, size=5)
    hp_residual = gray - smoothed
    hp_std = float(np.std(hp_residual))

    ch_corr = _channel_correlation(arr)

    median_residual = _median_residual_analysis(gray)
    
    gradient_noise = _gradient_noise_estimation(gray)
    
    noise_floor = _estimate_noise_floor(gray)

    sub_scores = {}

    if lap_std < 2.5:
        sub_scores["smoothness"] = 0.88
    elif lap_std < 5.0:
        sub_scores["smoothness"] = 0.68
    elif lap_std < 12.0:
        sub_scores["smoothness"] = 0.42
    elif lap_std < 30.0:
        sub_scores["smoothness"] = 0.25
    else:
        sub_scores["smoothness"] = 0.48

    if kurt < 0.4:
        sub_scores["kurtosis"] = 0.82
    elif kurt < 1.2:
        sub_scores["kurtosis"] = 0.62
    elif kurt < 3.5:
        sub_scores["kurtosis"] = 0.42
    elif kurt < 7.0:
        sub_scores["kurtosis"] = 0.25
    else:
        sub_scores["kurtosis"] = 0.38

    if local_cv < 0.25:
        sub_scores["local_uniformity"] = 0.82
    elif local_cv < 0.45:
        sub_scores["local_uniformity"] = 0.58
    elif local_cv < 0.70:
        sub_scores["local_uniformity"] = 0.38
    else:
        sub_scores["local_uniformity"] = 0.20

    if hp_std < 1.8:
        sub_scores["hp_energy"] = 0.82
    elif hp_std < 4.5:
        sub_scores["hp_energy"] = 0.58
    elif hp_std < 10.0:
        sub_scores["hp_energy"] = 0.38
    else:
        sub_scores["hp_energy"] = 0.22

    if ch_corr < 0.82:
        sub_scores["channel_corr"] = 0.75
    elif ch_corr < 0.90:
        sub_scores["channel_corr"] = 0.52
    else:
        sub_scores["channel_corr"] = 0.28

    if median_residual < 1.5:
        sub_scores["median_residual"] = 0.80
    elif median_residual < 3.5:
        sub_scores["median_residual"] = 0.55
    elif median_residual < 7.0:
        sub_scores["median_residual"] = 0.35
    else:
        sub_scores["median_residual"] = 0.22

    if gradient_noise < 0.8:
        sub_scores["gradient_noise"] = 0.78
    elif gradient_noise < 2.0:
        sub_scores["gradient_noise"] = 0.52
    elif gradient_noise < 4.5:
        sub_scores["gradient_noise"] = 0.35
    else:
        sub_scores["gradient_noise"] = 0.22

    if noise_floor < 1.0:
        sub_scores["noise_floor"] = 0.80
    elif noise_floor < 2.5:
        sub_scores["noise_floor"] = 0.55
    elif noise_floor < 5.0:
        sub_scores["noise_floor"] = 0.35
    else:
        sub_scores["noise_floor"] = 0.22

    weights = {
        "smoothness": 0.22,
        "kurtosis": 0.14,
        "local_uniformity": 0.18,
        "hp_energy": 0.10,
        "channel_corr": 0.10,
        "median_residual": 0.10,
        "gradient_noise": 0.08,
        "noise_floor": 0.08,
    }
    final_score = sum(weights[k] * sub_scores[k] for k in weights)

    if final_score > 0.68:
        signal = "noise pattern strongly suggests AI"
    elif final_score > 0.55:
        signal = "noise anomalies suggest AI"
    elif final_score < 0.32:
        signal = "natural camera noise signature"
    elif final_score < 0.42:
        signal = "likely real photograph"
    else:
        signal = "noise analysis inconclusive"

    return {
        "score": round(final_score, 4),
        "noise_std": round(lap_std, 3),
        "kurtosis": round(kurt, 3),
        "local_variance_cv": round(local_cv, 3),
        "hp_std": round(hp_std, 3),
        "channel_correlation": round(ch_corr, 3),
        "median_residual": round(median_residual, 3),
        "gradient_noise": round(gradient_noise, 3),
        "noise_floor": round(noise_floor, 3),
        "sub_scores": {k: round(v, 3) for k, v in sub_scores.items()},
        "signal": signal
    }


def _kurtosis(x: np.ndarray) -> float:
    mu = x.mean()
    sigma = x.std() + 1e-8
    return float(np.mean(((x - mu) / sigma) ** 4) - 3)


def _compute_block_variances(gray: np.ndarray, block_size: int) -> np.ndarray:
    h, w = gray.shape
    variances = []
    for y in range(0, h - block_size + 1, block_size):
        for x in range(0, w - block_size + 1, block_size):
            block = gray[y:y + block_size, x:x + block_size]
            variances.append(np.var(block))
    return np.array(variances) if variances else np.array([1.0])


def _channel_correlation(arr: np.ndarray) -> float:
    flat = [arr[:, :, i].flatten() for i in range(3)]
    pairs = [(0, 1), (0, 2), (1, 2)]
    corrs = []
    for a, b in pairs:
        if flat[a].std() > 0 and flat[b].std() > 0:
            corr = float(np.corrcoef(flat[a], flat[b])[0, 1])
            corrs.append(abs(corr))
    return float(np.mean(corrs)) if corrs else 0.5


def _median_residual_analysis(gray: np.ndarray) -> float:
    med = median_filter(gray, size=3)
    residual = gray - med
    return float(np.std(residual))


def _gradient_noise_estimation(gray: np.ndarray) -> float:
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    
    gx_mad = np.median(np.abs(gx - np.median(gx)))
    gy_mad = np.median(np.abs(gy - np.median(gy)))
    
    return float((gx_mad + gy_mad) / 2)


def _estimate_noise_floor(gray: np.ndarray) -> float:
    block_size = 32
    h, w = gray.shape
    min_stds = []
    
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            block = gray[i:i+block_size, j:j+block_size]
            min_stds.append(np.std(block))
    
    if len(min_stds) < 4:
        return 2.0
    
    min_stds.sort()
    bottom_10_percent = min_stds[:max(1, len(min_stds) // 10)]
    
    return float(np.mean(bottom_10_percent))
