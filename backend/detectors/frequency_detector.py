import numpy as np
from PIL import Image
import io

_ANALYSIS_SIZE = 512


def analyze_frequency(image_bytes: bytes) -> dict:
    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
    arr = np.array(img_resized, dtype=np.float32)

    window = np.outer(np.hanning(arr.shape[0]), np.hanning(arr.shape[1]))
    fft = np.fft.fft2(arr * window)
    fft_shifted = np.fft.fftshift(fft)
    power = np.abs(fft_shifted) ** 2
    log_power = np.log1p(np.abs(fft_shifted))

    h, w = log_power.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    spectral_slope = _fit_spectral_slope(power, dist, h, w)
    azimuthal_cv = _compute_azimuthal_variance(log_power, cx, cy, dist)
    periodic_score = _detect_periodic_artifacts(log_power, dist, h, w)
    vhf_ratio = _vhf_energy_ratio(log_power, dist, h, w)
    vae_score = _detect_vae_artifacts(log_power, dist, h, w)
    texture_regularity = _texture_regularity_score(arr)

    sub_scores = {}

    slope_dev = abs(spectral_slope - 2.0)
    if slope_dev < 0.25:
        sub_scores["spectral_slope"] = 0.22
    elif slope_dev < 0.5:
        sub_scores["spectral_slope"] = 0.40
    elif slope_dev < 0.8:
        sub_scores["spectral_slope"] = 0.60
    else:
        sub_scores["spectral_slope"] = 0.78

    if azimuthal_cv < 0.03:
        sub_scores["azimuthal"] = 0.82
    elif azimuthal_cv < 0.06:
        sub_scores["azimuthal"] = 0.62
    elif azimuthal_cv < 0.12:
        sub_scores["azimuthal"] = 0.42
    else:
        sub_scores["azimuthal"] = 0.22

    if periodic_score > 0.25:
        sub_scores["periodic"] = 0.85
    elif periodic_score > 0.12:
        sub_scores["periodic"] = 0.62
    elif periodic_score > 0.04:
        sub_scores["periodic"] = 0.42
    else:
        sub_scores["periodic"] = 0.22

    if vhf_ratio < 0.50:
        sub_scores["vhf_energy"] = 0.78
    elif vhf_ratio < 0.62:
        sub_scores["vhf_energy"] = 0.55
    elif vhf_ratio < 0.75:
        sub_scores["vhf_energy"] = 0.38
    else:
        sub_scores["vhf_energy"] = 0.22

    if vae_score > 0.6:
        sub_scores["vae_artifacts"] = 0.80
    elif vae_score > 0.4:
        sub_scores["vae_artifacts"] = 0.55
    elif vae_score > 0.2:
        sub_scores["vae_artifacts"] = 0.35
    else:
        sub_scores["vae_artifacts"] = 0.20

    if texture_regularity > 0.7:
        sub_scores["texture_regularity"] = 0.75
    elif texture_regularity > 0.5:
        sub_scores["texture_regularity"] = 0.50
    else:
        sub_scores["texture_regularity"] = 0.25

    weights = {
        "spectral_slope": 0.18,
        "azimuthal": 0.18,
        "periodic": 0.22,
        "vhf_energy": 0.15,
        "vae_artifacts": 0.15,
        "texture_regularity": 0.12,
    }
    final_score = sum(weights[k] * sub_scores[k] for k in weights)

    if final_score > 0.68:
        signal = "strong AI frequency patterns detected"
    elif final_score > 0.55:
        signal = "frequency anomalies suggest AI"
    elif final_score < 0.32:
        signal = "natural frequency distribution"
    elif final_score < 0.42:
        signal = "likely real photograph"
    else:
        signal = "frequency analysis inconclusive"

    return {
        "score": round(final_score, 4),
        "spectral_slope": round(float(spectral_slope), 3),
        "azimuthal_cv": round(float(azimuthal_cv), 3),
        "periodic_score": round(float(periodic_score), 3),
        "vhf_ratio": round(float(vhf_ratio), 3),
        "vae_score": round(float(vae_score), 3),
        "texture_regularity": round(float(texture_regularity), 3),
        "sub_scores": {k: round(v, 3) for k, v in sub_scores.items()},
        "signal": signal
    }


def _fit_spectral_slope(power, dist, h, w):
    max_freq = min(h, w) // 2
    bin_edges = np.linspace(1, max_freq, 30)
    freqs, means = [], []
    for i in range(len(bin_edges) - 1):
        mask = (dist >= bin_edges[i]) & (dist < bin_edges[i + 1])
        if np.any(mask):
            means.append(np.log(power[mask].mean() + 1e-12))
            freqs.append(np.log((bin_edges[i] + bin_edges[i + 1]) / 2))
    if len(freqs) < 5:
        return 2.0
    freqs_arr = np.array(freqs)
    means_arr = np.array(means)
    A = np.vstack([freqs_arr, np.ones(len(freqs_arr))]).T
    try:
        slope, _ = np.linalg.lstsq(A, means_arr, rcond=None)[0]
        return float(-slope)
    except:
        return 2.0


def _compute_azimuthal_variance(log_power, cx, cy, dist):
    h, w = log_power.shape
    y, x = np.ogrid[:h, :w]
    ring_mask = (dist > 20) & (dist < 100)
    if not np.any(ring_mask):
        return 0.1
    angles = np.arctan2(y - cy, x - cx)
    n_bins = 24
    bin_means = []
    for i in range(n_bins):
        a_min = -np.pi + i * (2 * np.pi / n_bins)
        a_max = a_min + (2 * np.pi / n_bins)
        mask = ring_mask & (angles >= a_min) & (angles < a_max)
        if np.any(mask):
            bin_means.append(log_power[mask].mean())
    if len(bin_means) < 8:
        return 0.1
    arr = np.array(bin_means)
    return float(np.std(arr) / (np.mean(arr) + 1e-8))


def _detect_periodic_artifacts(log_power, dist, h, w):
    mid_mask = (dist > 30) & (dist < 120)
    if not np.any(mid_mask):
        return 0.0
    ring_vals = log_power[mid_mask]
    mean_val = ring_vals.mean()
    std_val = ring_vals.std() + 1e-8
    z_scores = (ring_vals - mean_val) / std_val
    spike_fraction = float((z_scores > 3.0).mean())
    return min(spike_fraction * 10, 1.0)


def _vhf_energy_ratio(log_power, dist, h, w):
    max_freq = min(h, w) // 2
    vhf_threshold = max_freq * 0.70
    total_mask = dist > 5
    vhf_mask = dist > vhf_threshold
    if not np.any(total_mask):
        return 0.7
    total_energy = log_power[total_mask].mean()
    vhf_energy = log_power[vhf_mask].mean() if np.any(vhf_mask) else 0.0
    ratio = vhf_energy / (total_energy + 1e-8)
    return float(np.clip(ratio, 0, 1))


def _detect_vae_artifacts(log_power, dist, h, w):
    cx, cy = w // 2, h // 2
    
    vae_periods = [8, 16, 32, 64]
    artifact_energy = 0
    
    for period in vae_periods:
        freq = _ANALYSIS_SIZE / period
        ring_inner = freq - 2
        ring_outer = freq + 2
        ring_mask = (dist > ring_inner) & (dist < ring_outer)
        if np.any(ring_mask):
            ring_energy = log_power[ring_mask].mean()
            artifact_energy += ring_energy
    
    total_energy = log_power.mean()
    normalized_artifact = artifact_energy / (total_energy * len(vae_periods) + 1e-8)
    
    return float(np.clip(normalized_artifact - 1.0, 0, 1))


def _texture_regularity_score(arr):
    h, w = arr.shape
    block_size = 64
    block_stds = []
    
    for i in range(0, h - block_size, block_size // 2):
        for j in range(0, w - block_size, block_size // 2):
            block = arr[i:i+block_size, j:j+block_size]
            block_stds.append(np.std(block))
    
    if len(block_stds) < 4:
        return 0.5
    
    cv = np.std(block_stds) / (np.mean(block_stds) + 1e-8)
    regularity = 1.0 - np.clip(cv, 0, 1)
    
    return float(regularity)
