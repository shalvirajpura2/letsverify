"""
Invisible Watermark Detector
Detects steganographic watermarks and AI-generated image markers.
Targets: SynthID patterns, LSB watermarks, frequency-domain signatures.
"""

import numpy as np
from PIL import Image
import cv2
from scipy import fftpack
from scipy import stats


def _analyze_watermarks_internal(image: Image.Image) -> dict:
    """
    Comprehensive invisible watermark detection.
    
    Detects:
    1. LSB steganography patterns
    2. Frequency domain watermarks (SynthID-like)
    3. Statistical anomalies in pixel values
    4. Color channel correlations typical of watermarks
    """
    try:
        img_array = np.array(image.convert('RGB'))
        results = {
            "watermark_detected": False,
            "watermark_probability": 0.0,
            "detection_methods": {}
        }
        
        # 1. LSB Analysis
        lsb_result = _analyze_lsb_patterns(img_array)
        results["detection_methods"]["lsb"] = lsb_result
        
        # 2. Frequency domain watermark detection
        freq_result = _analyze_frequency_watermarks(img_array)
        results["detection_methods"]["frequency"] = freq_result
        
        # 3. Statistical anomaly detection
        stat_result = _analyze_statistical_anomalies(img_array)
        results["detection_methods"]["statistical"] = stat_result
        
        # 4. Channel correlation analysis
        channel_result = _analyze_channel_correlations(img_array)
        results["detection_methods"]["channel"] = channel_result
        
        # 5. Block-based watermark detection
        block_result = _analyze_block_patterns(img_array)
        results["detection_methods"]["block"] = block_result
        
        # 6. SynthID-like pattern detection
        synthid_result = _detect_synthid_patterns(img_array)
        results["detection_methods"]["synthid"] = synthid_result
        
        # Calculate overall watermark probability
        scores = []
        weights = []
        
        if lsb_result.get("anomaly_score"):
            scores.append(lsb_result["anomaly_score"])
            weights.append(0.2)
            
        if freq_result.get("watermark_score"):
            scores.append(freq_result["watermark_score"])
            weights.append(0.25)
            
        if stat_result.get("anomaly_score"):
            scores.append(stat_result["anomaly_score"])
            weights.append(0.15)
            
        if channel_result.get("correlation_anomaly"):
            scores.append(channel_result["correlation_anomaly"])
            weights.append(0.15)
            
        if block_result.get("pattern_score"):
            scores.append(block_result["pattern_score"])
            weights.append(0.1)
            
        if synthid_result.get("detection_score"):
            scores.append(synthid_result["detection_score"])
            weights.append(0.15)
        
        if scores:
            weights = np.array(weights)
            weights = weights / weights.sum()
            results["watermark_probability"] = float(np.average(scores, weights=weights))
        
        # Threshold for detection
        results["watermark_detected"] = results["watermark_probability"] > 0.6
        
        return results
        
    except Exception as e:
        return {
            "watermark_detected": False,
            "watermark_probability": 0.0,
            "error": str(e)
        }


def _analyze_lsb_patterns(img_array: np.ndarray) -> dict:
    """
    Analyze Least Significant Bit patterns.
    AI watermarks often embed data in LSBs.
    """
    result = {
        "anomaly_score": 0.0,
        "lsb_entropy": 0.0,
        "chi_square_p": 0.0
    }
    
    try:
        # Extract LSB plane
        lsb_planes = []
        for channel in range(3):
            lsb = img_array[:, :, channel] & 1
            lsb_planes.append(lsb)
        
        # Calculate LSB entropy for each channel
        entropies = []
        for lsb in lsb_planes:
            flat = lsb.flatten()
            # Count 0s and 1s
            counts = np.bincount(flat, minlength=2)
            probs = counts / len(flat)
            probs = probs[probs > 0]
            entropy = -np.sum(probs * np.log2(probs))
            entropies.append(entropy)
        
        avg_entropy = np.mean(entropies)
        result["lsb_entropy"] = float(avg_entropy)
        
        # Perfect random = entropy of 1.0
        # Natural images have slightly lower entropy
        # Watermarked images often have very high (near 1.0) or structured entropy
        
        # Chi-square test for randomness
        for lsb in lsb_planes:
            flat = lsb.flatten()
            # Pair consecutive bits
            if len(flat) % 2 == 1:
                flat = flat[:-1]
            pairs = flat.reshape(-1, 2)
            
            # Count pair frequencies
            pair_values = pairs[:, 0] * 2 + pairs[:, 1]
            observed = np.bincount(pair_values, minlength=4)
            expected = np.ones(4) * len(pairs) / 4
            
            if np.all(expected > 0):
                chi2, p_value = stats.chisquare(observed, expected)
                result["chi_square_p"] = float(p_value)
                
                # Very low p-value indicates non-random (possibly watermarked)
                # Very high p-value (too random) also suspicious
                if p_value < 0.01 or p_value > 0.99:
                    result["anomaly_score"] = 0.7
                elif p_value < 0.05 or p_value > 0.95:
                    result["anomaly_score"] = 0.5
                else:
                    result["anomaly_score"] = 0.3
                break
                
    except Exception:
        result["anomaly_score"] = 0.0
    
    return result


def _analyze_frequency_watermarks(img_array: np.ndarray) -> dict:
    """
    Detect frequency-domain watermarks.
    SynthID and similar embed patterns in DCT/DFT coefficients.
    """
    result = {
        "watermark_score": 0.0,
        "spectral_peaks": 0,
        "periodic_patterns": False
    }
    
    try:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY).astype(np.float32)
        
        # Apply 2D DFT
        dft = np.fft.fft2(gray)
        dft_shift = np.fft.fftshift(dft)
        magnitude = np.abs(dft_shift)
        
        # Log transform for visualization
        log_magnitude = np.log1p(magnitude)
        
        # Look for periodic peaks (watermark signatures)
        h, w = log_magnitude.shape
        center_y, center_x = h // 2, w // 2
        
        # Exclude center (DC component)
        mask = np.ones_like(log_magnitude, dtype=bool)
        mask[center_y-5:center_y+5, center_x-5:center_x+5] = False
        
        # Find peaks above threshold
        threshold = np.mean(log_magnitude[mask]) + 3 * np.std(log_magnitude[mask])
        peaks = log_magnitude > threshold
        peaks[~mask] = False
        
        peak_count = np.sum(peaks)
        result["spectral_peaks"] = int(peak_count)
        
        # Check for symmetric peaks (typical of watermarks)
        if peak_count > 0:
            peak_coords = np.where(peaks)
            
            # Check symmetry around center
            symmetric_pairs = 0
            for y, x in zip(peak_coords[0], peak_coords[1]):
                mirror_y = 2 * center_y - y
                mirror_x = 2 * center_x - x
                if 0 <= mirror_y < h and 0 <= mirror_x < w:
                    if peaks[mirror_y, mirror_x]:
                        symmetric_pairs += 1
            
            symmetry_ratio = symmetric_pairs / max(1, peak_count)
            
            # High symmetry in peaks suggests watermark
            if symmetry_ratio > 0.5 and peak_count > 10:
                result["periodic_patterns"] = True
                result["watermark_score"] = min(0.8, symmetry_ratio)
            else:
                result["watermark_score"] = min(0.4, peak_count / 100)
                
    except Exception:
        pass
    
    return result


def _analyze_statistical_anomalies(img_array: np.ndarray) -> dict:
    """
    Detect statistical anomalies that suggest hidden data.
    """
    result = {
        "anomaly_score": 0.0,
        "histogram_anomaly": False,
        "value_distribution": "normal"
    }
    
    try:
        anomalies = []
        
        for channel in range(3):
            values = img_array[:, :, channel].flatten()
            
            # Check histogram for unusual patterns
            hist, bins = np.histogram(values, bins=256, range=(0, 256))
            
            # Natural images have smooth histograms
            # Watermarked images may have comb patterns
            hist_diff = np.abs(np.diff(hist))
            avg_diff = np.mean(hist_diff)
            max_diff = np.max(hist_diff)
            
            # Ratio indicates regularity
            if avg_diff > 0:
                regularity = max_diff / avg_diff
                if regularity > 10:
                    anomalies.append(0.6)
                elif regularity > 5:
                    anomalies.append(0.4)
                else:
                    anomalies.append(0.2)
                    
            # Check for unusual even/odd distribution (LSB watermark sign)
            even_count = np.sum(values % 2 == 0)
            odd_count = np.sum(values % 2 == 1)
            ratio = even_count / max(1, odd_count)
            
            if ratio < 0.9 or ratio > 1.1:
                result["histogram_anomaly"] = True
                anomalies.append(0.5)
        
        if anomalies:
            result["anomaly_score"] = float(np.mean(anomalies))
            
    except Exception:
        pass
    
    return result


def _analyze_channel_correlations(img_array: np.ndarray) -> dict:
    """
    Analyze correlations between color channels.
    Watermarks often create unusual inter-channel patterns.
    """
    result = {
        "correlation_anomaly": 0.0,
        "channel_correlations": []
    }
    
    try:
        r = img_array[:, :, 0].flatten().astype(np.float32)
        g = img_array[:, :, 1].flatten().astype(np.float32)
        b = img_array[:, :, 2].flatten().astype(np.float32)
        
        # Calculate correlations
        rg_corr = np.corrcoef(r, g)[0, 1]
        rb_corr = np.corrcoef(r, b)[0, 1]
        gb_corr = np.corrcoef(g, b)[0, 1]
        
        result["channel_correlations"] = [
            float(rg_corr), float(rb_corr), float(gb_corr)
        ]
        
        # Natural images typically have high channel correlations
        # Watermarks can reduce or create unusual correlation patterns
        avg_corr = np.mean([rg_corr, rb_corr, gb_corr])
        corr_variance = np.var([rg_corr, rb_corr, gb_corr])
        
        # Unusual correlation patterns
        if avg_corr < 0.7:
            result["correlation_anomaly"] = 0.5
        if corr_variance > 0.1:
            result["correlation_anomaly"] = max(result["correlation_anomaly"], 0.6)
            
        # LSB correlations
        r_lsb = (img_array[:, :, 0] & 1).flatten()
        g_lsb = (img_array[:, :, 1] & 1).flatten()
        b_lsb = (img_array[:, :, 2] & 1).flatten()
        
        # In natural images, LSBs are somewhat correlated
        # In watermarked images, they may be independent or highly structured
        lsb_rg = np.corrcoef(r_lsb.astype(float), g_lsb.astype(float))[0, 1]
        
        if abs(lsb_rg) > 0.3:  # Unusual LSB correlation
            result["correlation_anomaly"] = max(result["correlation_anomaly"], 0.5)
            
    except Exception:
        pass
    
    return result


def _analyze_block_patterns(img_array: np.ndarray) -> dict:
    """
    Detect block-based watermarks (common in DCT watermarking).
    """
    result = {
        "pattern_score": 0.0,
        "block_regularity": 0.0
    }
    
    try:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        
        # Analyze 8x8 blocks (DCT block size)
        block_size = 8
        block_means = []
        
        for y in range(0, h - block_size, block_size):
            row_means = []
            for x in range(0, w - block_size, block_size):
                block = gray[y:y+block_size, x:x+block_size]
                lsb_block = block & 1
                row_means.append(np.mean(lsb_block))
            block_means.append(row_means)
        
        if block_means:
            block_array = np.array(block_means)
            
            # Check for regularity in block patterns
            row_var = np.var(np.mean(block_array, axis=1))
            col_var = np.var(np.mean(block_array, axis=0))
            
            result["block_regularity"] = float((row_var + col_var) / 2)
            
            # High regularity suggests watermark
            if result["block_regularity"] > 0.01:
                result["pattern_score"] = min(0.7, result["block_regularity"] * 10)
            else:
                result["pattern_score"] = 0.2
                
    except Exception:
        pass
    
    return result


def _detect_synthid_patterns(img_array: np.ndarray) -> dict:
    """
    Detect SynthID-like watermark patterns.
    Google's SynthID embeds imperceptible signals in AI-generated images.
    """
    result = {
        "detection_score": 0.0,
        "spectral_signature": False,
        "embedding_detected": False
    }
    
    try:
        # SynthID works in a learned latent space
        # We can detect statistical fingerprints
        
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY).astype(np.float32)
        
        # Multi-scale analysis
        scales = [1, 2, 4]
        scale_scores = []
        
        for scale in scales:
            if scale > 1:
                scaled = cv2.resize(gray, (gray.shape[1]//scale, gray.shape[0]//scale))
            else:
                scaled = gray
            
            # DCT analysis at this scale
            dct = cv2.dct(scaled)
            
            # Look for unusual patterns in mid-frequencies
            h, w = dct.shape
            mid_band = dct[h//4:3*h//4, w//4:3*w//4]
            
            # Statistical moments
            mean_val = np.mean(mid_band)
            std_val = np.std(mid_band)
            skew = stats.skew(mid_band.flatten())
            kurtosis = stats.kurtosis(mid_band.flatten())
            
            # Unusual statistics suggest hidden data
            score = 0.0
            if abs(skew) > 1:
                score += 0.3
            if kurtosis > 3:
                score += 0.3
            if std_val < np.mean(np.abs(dct)) * 0.5:
                score += 0.2
                
            scale_scores.append(score)
        
        result["detection_score"] = float(np.mean(scale_scores))
        
        if result["detection_score"] > 0.5:
            result["spectral_signature"] = True
            
        # Check for embedding in specific coefficient positions
        # (Common watermark locations)
        dct_full = cv2.dct(gray)
        h, w = dct_full.shape
        
        # Check diagonal coefficients
        diag_vals = [dct_full[i, i] for i in range(min(h, w, 50))]
        diag_variance = np.var(diag_vals)
        
        if diag_variance < np.var(dct_full) * 0.1:
            result["embedding_detected"] = True
            result["detection_score"] = max(result["detection_score"], 0.6)
            
    except Exception:
        pass
    
    return result


def get_watermark_score(image: Image.Image) -> tuple:
    """
    Get watermark detection score for the pipeline.
    
    Returns:
        (ai_probability, sub_scores)
        - Watermark detected = higher AI probability
    """
    results = _analyze_watermarks_internal(image)
    
    # Watermark presence suggests AI generation
    watermark_prob = results.get("watermark_probability", 0.0)
    
    # Scale to AI probability
    # Strong watermark detection = likely AI-generated
    ai_probability = watermark_prob * 0.8 + 0.1  # Base uncertainty
    
    if results.get("watermark_detected"):
        ai_probability = max(ai_probability, 0.7)
    
    sub_scores = {
        "detected": results.get("watermark_detected", False),
        "probability": watermark_prob
    }
    
    methods = results.get("detection_methods", {})
    if methods.get("lsb", {}).get("anomaly_score"):
        sub_scores["lsb_anomaly"] = methods["lsb"]["anomaly_score"]
    if methods.get("frequency", {}).get("watermark_score"):
        sub_scores["frequency_watermark"] = methods["frequency"]["watermark_score"]
    if methods.get("synthid", {}).get("detection_score"):
        sub_scores["synthid_pattern"] = methods["synthid"]["detection_score"]
    
    return ai_probability, sub_scores


def analyze_watermarks(image_bytes: bytes) -> dict:
    """
    Main entry point for watermark analysis.
    Takes raw image bytes, returns dict with score for pipeline integration.
    """
    try:
        import io
        image = Image.open(io.BytesIO(image_bytes))
        ai_probability, sub_scores = get_watermark_score(image)
        
        return {
            "score": ai_probability,
            "watermark_detected": sub_scores.get("detected", False),
            "probability": sub_scores.get("probability", 0.0),
            "lsb_anomaly": sub_scores.get("lsb_anomaly"),
            "frequency_watermark": sub_scores.get("frequency_watermark"),
            "synthid_pattern": sub_scores.get("synthid_pattern"),
            "sub_scores": sub_scores
        }
    except Exception as e:
        return {
            "score": 0.5,
            "error": str(e)
        }
