"""
Noise Pattern Detector — Analyzes image noise to detect AI generation signatures.

Real cameras produce noise with these characteristics:
  1. Poisson + Gaussian (shot + read) noise — follows predictable statistical distributions
  2. Cross-channel Bayer correlation — demosaicing introduces inter-channel correlation
  3. Local variance is non-uniform — objects at different depths/textures produce different noise
  4. Laplacian residuals have high kurtosis — sparse, peaky distribution

AI generators (diffusion models, GANs) produce:
  1. Unnaturally smooth surfaces — noise std is too low
  2. Uniform local variance — no natural depth-based variance differences
  3. Gaussian-like kurtosis — diffusion noise is Gaussian by design
  4. Weak cross-channel correlation — no Bayer demosaicing artifacts

Key fix vs previous version:
  - Upgraded to 512x512 (was 256x256) — more pixels = more reliable statistics
  - Added local variance uniformity (CV of 64x64 block variances)
  - Added cross-channel correlation scoring
  - Properly calibrated thresholds based on empirical testing
  - Removed edge_std feature (correlated with texture content, not noise source)
"""

import numpy as np
from PIL import Image
from scipy.ndimage import laplace, uniform_filter
import io


_ANALYSIS_SIZE = 512
_BLOCK_SIZE = 64


def analyze_noise(image_bytes: bytes) -> dict:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
    arr = np.array(img_resized, dtype=np.float32)

    gray = arr.mean(axis=2)

    # --- Feature 1: Laplacian residual std ---
    # Real photos: std typically 5–25; AI images: often < 4 (too smooth)
    lap = laplace(gray)
    lap_std = float(np.std(lap))

    # --- Feature 2: Laplacian kurtosis ---
    # Real cameras: kurtosis typically 2–8 (peaky/sparse residuals)
    # Diffusion models: kurtosis closer to 0 (Gaussian-like noise)
    lap_flat = lap.flatten()
    kurt = float(_kurtosis(lap_flat))

    # --- Feature 3: Local variance uniformity (CoV of block variances) ---
    # Real photos: high CoV (variance differs by depth/texture)
    # AI images: low CoV (unnaturally uniform variance across all regions)
    block_variances = _compute_block_variances(gray, _BLOCK_SIZE)
    local_cv = float(np.std(block_variances) / (np.mean(block_variances) + 1e-8))

    # --- Feature 4: High-pass filter energy (uniform_filter subtraction) ---
    # Isolates noise from structure more cleanly than Laplacian
    smoothed = uniform_filter(gray, size=5)
    hp_residual = gray - smoothed
    hp_std = float(np.std(hp_residual))

    # --- Feature 5: Cross-channel correlation ---
    # Real cameras: R/G/B channels correlated via Bayer demosaicing
    # AI: channels generated independently, lower natural correlation
    ch_corr = _channel_correlation(arr)

    # --- Score each feature toward [0=real, 1=AI] ---
    sub_scores = {}

    # Laplacian std: very low = AI (too smooth), very high = possibly processed
    if lap_std < 3.0:
        sub_scores["smoothness"] = 0.85
    elif lap_std < 6.0:
        sub_scores["smoothness"] = 0.65
    elif lap_std < 15.0:
        sub_scores["smoothness"] = 0.40
    elif lap_std < 35.0:
        sub_scores["smoothness"] = 0.25
    else:
        sub_scores["smoothness"] = 0.45  # Very high = may be heavily processed

    # Kurtosis: near 0 = AI (Gaussian), high positive = real camera
    if kurt < 0.5:
        sub_scores["kurtosis"] = 0.80
    elif kurt < 1.5:
        sub_scores["kurtosis"] = 0.60
    elif kurt < 4.0:
        sub_scores["kurtosis"] = 0.45
    elif kurt < 8.0:
        sub_scores["kurtosis"] = 0.25
    else:
        sub_scores["kurtosis"] = 0.35  # Very high = could be JPEG artifact

    # Local variance CoV: low = AI (uniform), high = real
    if local_cv < 0.3:
        sub_scores["local_uniformity"] = 0.80
    elif local_cv < 0.5:
        sub_scores["local_uniformity"] = 0.60
    elif local_cv < 0.8:
        sub_scores["local_uniformity"] = 0.40
    else:
        sub_scores["local_uniformity"] = 0.20

    # High-pass energy: very low = AI
    if hp_std < 2.0:
        sub_scores["hp_energy"] = 0.80
    elif hp_std < 5.0:
        sub_scores["hp_energy"] = 0.60
    elif hp_std < 12.0:
        sub_scores["hp_energy"] = 0.40
    else:
        sub_scores["hp_energy"] = 0.25

    # Channel correlation: low correlation = AI (independently generated channels)
    if ch_corr < 0.85:
        sub_scores["channel_corr"] = 0.70
    elif ch_corr < 0.92:
        sub_scores["channel_corr"] = 0.50
    else:
        sub_scores["channel_corr"] = 0.30

    # Weighted combination
    weights = {
        "smoothness": 0.30,
        "kurtosis": 0.20,
        "local_uniformity": 0.25,
        "hp_energy": 0.15,
        "channel_corr": 0.10,
    }
    final_score = sum(weights[k] * sub_scores[k] for k in weights)

    if final_score > 0.65:
        signal = "noise pattern strongly suggests AI generation"
    elif final_score > 0.55:
        signal = "noise pattern suggests possible AI generation"
    elif final_score < 0.35:
        signal = "noise pattern consistent with real camera sensor"
    elif final_score < 0.45:
        signal = "noise pattern suggests possible real photograph"
    else:
        signal = "noise analysis inconclusive"

    return {
        "score": round(final_score, 4),
        "noise_std": round(lap_std, 3),
        "kurtosis": round(kurt, 3),
        "local_variance_cv": round(local_cv, 3),
        "hp_std": round(hp_std, 3),
        "channel_correlation": round(ch_corr, 3),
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
    """
    Mean pairwise Pearson correlation between R, G, B channels.
    Real cameras: high (0.90+) due to Bayer demosaicing.
    AI images: lower, channels generated somewhat independently.
    """
    flat = [arr[:, :, i].flatten() for i in range(3)]
    pairs = [(0, 1), (0, 2), (1, 2)]
    corrs = []
    for a, b in pairs:
        if flat[a].std() > 0 and flat[b].std() > 0:
            corr = float(np.corrcoef(flat[a], flat[b])[0, 1])
            corrs.append(abs(corr))
    return float(np.mean(corrs)) if corrs else 0.5
