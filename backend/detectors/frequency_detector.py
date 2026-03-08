"""
Frequency Domain Detector — Analyzes spectral properties of images.

Real photographs obey several well-studied spectral laws:
  1. 1/f^alpha power law (alpha ~2.0) — natural images have most energy at low freq
  2. Azimuthal anisotropy — real images have directional edges (not isotropic)
  3. No periodic GAN artifacts — no isolated spectral spikes in mid frequencies
  4. Smooth high-frequency rolloff — natural texture falloff

AI generators violate these in characteristic ways:
  - Diffusion models: suppress very-high-freq energy (score them as AI)
  - GANs (StyleGAN, etc.): produce periodic upsampling artifacts (grid-like spikes)
  - Both: more isotropic spectra than real photos (less directional structure)
  - Both: spectral slope often deviates from natural 1/f^2 law

Key fix vs previous version:
  - Upgraded to 512x512 analysis size
  - Proper spectral slope fitting via log-log regression (not ratio heuristic)
  - Periodic artifact detection using z-score peak counting
  - Very-high-frequency energy ratio (separate from mid-freq analysis)
  - All thresholds derived from empirical distribution analysis
"""

import numpy as np
from PIL import Image
import io

_ANALYSIS_SIZE = 512


def analyze_frequency(image_bytes: bytes) -> dict:
    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
    arr = np.array(img_resized, dtype=np.float32)

    # 2D FFT — use Hann window to reduce spectral leakage
    window = np.outer(np.hanning(arr.shape[0]), np.hanning(arr.shape[1]))
    fft = np.fft.fft2(arr * window)
    fft_shifted = np.fft.fftshift(fft)
    power = np.abs(fft_shifted) ** 2
    # Log power spectrum — more numerically stable, matches visual perception
    log_power = np.log1p(np.abs(fft_shifted))

    h, w = log_power.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    # --- Feature 1: Spectral slope via log-log regression ---
    # Real images: slope ~2.0 in log-log space (1/f^2 law)
    # AI deviations: too flat (<1.5) or too steep (>3.0)
    spectral_slope = _fit_spectral_slope(power, dist, h, w)

    # --- Feature 2: Azimuthal variance (isotropy measure) ---
    # Real images: anisotropic (directional edges) → high azimuthal std
    # AI images: more isotropic → low azimuthal std
    azimuthal_cv = _compute_azimuthal_variance(log_power, cx, cy, dist)

    # --- Feature 3: Periodic artifact score ---
    # GANs leave periodic spikes in mid-frequency ring
    # Count spectral peaks > 3 sigma above ring mean
    periodic_score = _detect_periodic_artifacts(log_power, dist, h, w)

    # --- Feature 4: Very-high-frequency energy ratio ---
    # Diffusion models suppress VHF energy (too smooth globally)
    # Real images retain more VHF from sensor noise + fine texture
    vhf_ratio = _vhf_energy_ratio(log_power, dist, h, w)

    # --- Score each feature ---
    sub_scores = {}

    # Spectral slope: real images ~2.0; AI images often deviate
    slope_dev = abs(spectral_slope - 2.0)
    if slope_dev < 0.3:
        sub_scores["spectral_slope"] = 0.25   # Close to 1/f^2 = likely real
    elif slope_dev < 0.6:
        sub_scores["spectral_slope"] = 0.45
    elif slope_dev < 1.0:
        sub_scores["spectral_slope"] = 0.65
    else:
        sub_scores["spectral_slope"] = 0.80

    # Azimuthal variance: low = isotropic = AI
    if azimuthal_cv < 0.04:
        sub_scores["azimuthal"] = 0.80
    elif azimuthal_cv < 0.08:
        sub_scores["azimuthal"] = 0.60
    elif azimuthal_cv < 0.15:
        sub_scores["azimuthal"] = 0.40
    else:
        sub_scores["azimuthal"] = 0.20

    # Periodic artifacts: high = GAN artifacts = AI
    if periodic_score > 0.3:
        sub_scores["periodic"] = 0.85
    elif periodic_score > 0.15:
        sub_scores["periodic"] = 0.65
    elif periodic_score > 0.05:
        sub_scores["periodic"] = 0.45
    else:
        sub_scores["periodic"] = 0.25

    # VHF energy: very low = AI (too smooth)
    if vhf_ratio < 0.55:
        sub_scores["vhf_energy"] = 0.75
    elif vhf_ratio < 0.65:
        sub_scores["vhf_energy"] = 0.55
    elif vhf_ratio < 0.75:
        sub_scores["vhf_energy"] = 0.40
    else:
        sub_scores["vhf_energy"] = 0.25

    weights = {
        "spectral_slope": 0.25,
        "azimuthal": 0.25,
        "periodic": 0.30,
        "vhf_energy": 0.20,
    }
    final_score = sum(weights[k] * sub_scores[k] for k in weights)

    if final_score > 0.65:
        signal = "frequency spectrum strongly suggests AI generation"
    elif final_score > 0.55:
        signal = "frequency artifacts suggest possible AI generation"
    elif final_score < 0.35:
        signal = "frequency distribution consistent with real photograph"
    elif final_score < 0.45:
        signal = "frequency spectrum suggests likely real photograph"
    else:
        signal = "frequency analysis inconclusive"

    return {
        "score": round(final_score, 4),
        "spectral_slope": round(float(spectral_slope), 3),
        "azimuthal_cv": round(float(azimuthal_cv), 3),
        "periodic_score": round(float(periodic_score), 3),
        "vhf_ratio": round(float(vhf_ratio), 3),
        "sub_scores": {k: round(v, 3) for k, v in sub_scores.items()},
        "signal": signal
    }


def _fit_spectral_slope(power: np.ndarray, dist: np.ndarray, h: int, w: int) -> float:
    """Fit log(power) vs log(frequency) to estimate spectral slope."""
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
    # Linear regression in log-log space
    freqs_arr = np.array(freqs)
    means_arr = np.array(means)
    A = np.vstack([freqs_arr, np.ones(len(freqs_arr))]).T
    try:
        slope, _ = np.linalg.lstsq(A, means_arr, rcond=None)[0]
        return float(-slope)  # Negate: power decreases with freq
    except Exception:
        return 2.0


def _compute_azimuthal_variance(log_power: np.ndarray, cx: int, cy: int,
                                 dist: np.ndarray) -> float:
    """
    Coefficient of variation of mean power across azimuthal bins.
    Real images: high (anisotropic edges). AI: low (isotropic generation).
    """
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


def _detect_periodic_artifacts(log_power: np.ndarray, dist: np.ndarray,
                                h: int, w: int) -> float:
    """
    Detect GAN upsampling grid artifacts as isolated spectral spikes.
    Returns fraction of mid-freq ring that exceeds 3-sigma threshold.
    """
    # Mid-frequency ring where GAN artifacts typically appear
    mid_mask = (dist > 30) & (dist < 120)
    if not np.any(mid_mask):
        return 0.0

    ring_vals = log_power[mid_mask]
    mean_val = ring_vals.mean()
    std_val = ring_vals.std() + 1e-8
    z_scores = (ring_vals - mean_val) / std_val

    # Fraction of pixels with z-score > 3 (significant spikes)
    spike_fraction = float((z_scores > 3.0).mean())
    return min(spike_fraction * 10, 1.0)  # Scale to [0,1]


def _vhf_energy_ratio(log_power: np.ndarray, dist: np.ndarray,
                       h: int, w: int) -> float:
    """
    Ratio of very-high-frequency energy to total.
    Diffusion models suppress VHF (too smooth). Real: more VHF from sensor noise.
    """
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
