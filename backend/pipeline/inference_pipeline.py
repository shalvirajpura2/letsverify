"""
LetsVerify Inference Pipeline — Multi-signal fusion with adaptive weighting.

Architecture decisions:
  1. PRIMARY: HuggingFace classifier (ai_model) — carries 55% weight when available
     and confident. When unavailable or low-confidence, weight redistributed.
  2. SUPPORTING: metadata (15%), frequency (15%), noise (15%)
  3. VERDICT: 7-class system derived from fused confidence score
  4. CONSENSUS CHECK: flags if primary and supporting signals strongly disagree
  5. CALIBRATION: final score clipped to [0.03, 0.97] to avoid false certainty

7-class verdict system (avoids binary overconfidence):
  AI Generated          score > 0.85
  Likely AI Generated   score > 0.70
  Possibly AI Generated score > 0.57
  Uncertain             score 0.43–0.57
  Possibly Real         score > 0.30
  Likely Real           score > 0.15
  Real Photograph       score ≤ 0.15

Adaptive weighting:
  When primary model unavailable → redistribute its weight to supporting signals
  When primary model low_confidence → reduce its weight by 40%, redistribute rest
  When metadata has AI software signature → boost metadata weight
"""

import asyncio
import logging
from detectors.metadata_detector import analyze_metadata
from detectors.frequency_detector import analyze_frequency
from detectors.noise_detector import analyze_noise
from detectors.ai_detector import analyze_ai_model

logger = logging.getLogger(__name__)

# Base weights — must sum to 1.0
_BASE_WEIGHTS = {
    "ai_model":  0.55,
    "metadata":  0.15,
    "frequency": 0.15,
    "noise":     0.15,
}

# 7-class verdict thresholds (score = P(AI))
_VERDICT_THRESHOLDS = [
    (0.85, "ai_generated",      "AI Generated"),
    (0.70, "likely_ai",         "Likely AI Generated"),
    (0.57, "possibly_ai",       "Possibly AI Generated"),
    (0.43, "uncertain",         "Uncertain"),
    (0.30, "possibly_real",     "Possibly Real Photograph"),
    (0.15, "likely_real",       "Likely Real Photograph"),
    (0.00, "real",              "Real Photograph"),
]


async def run_pipeline(image_bytes: bytes, filename: str) -> dict:
    loop = asyncio.get_event_loop()

    try:
        ai_model, metadata, frequency, noise = await asyncio.gather(
            loop.run_in_executor(None, analyze_ai_model, image_bytes),
            loop.run_in_executor(None, analyze_metadata, image_bytes),
            loop.run_in_executor(None, analyze_frequency, image_bytes),
            loop.run_in_executor(None, analyze_noise, image_bytes),
        )
    except Exception as e:
        logger.error(f"pipeline error for {filename}: {e}")
        return {
            "result": "error", "result_class": "error",
            "confidence": 0.0, "confidence_pct": 0.0,
            "signals": {}, "filename": filename,
            "verdict": ["analysis failed"], "error": str(e)
        }

    signals = {
        "ai_model":  ai_model,
        "metadata":  metadata,
        "frequency": frequency,
        "noise":     noise,
    }

    # --- Adaptive weight calculation ---
    weights = dict(_BASE_WEIGHTS)
    model_available = "error" not in ai_model
    model_low_conf = ai_model.get("low_confidence", False)
    metadata_has_ai_sig = ai_model.get("ai_software_detected", False)

    if not model_available:
        # Redistribute all of ai_model's weight equally to supporting signals
        extra = weights["ai_model"] / 3
        weights["ai_model"] = 0.0
        weights["metadata"] += extra
        weights["frequency"] += extra
        weights["noise"] += extra
    elif model_low_conf:
        # Model is uncertain — reduce its influence, redistribute 40% of its weight
        reduction = weights["ai_model"] * 0.40
        extra = reduction / 3
        weights["ai_model"] -= reduction
        weights["metadata"] += extra
        weights["frequency"] += extra
        weights["noise"] += extra

    # Metadata AI signature is highly reliable — give it more weight
    if metadata.get("ai_software_detected", False):
        metadata_boost = 0.10
        weights["metadata"] = min(0.40, weights["metadata"] + metadata_boost)
        # Normalize
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}

    # Normalize weights to sum to 1.0 (float precision safety)
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}

    # --- Fused score ---
    fused_score = sum(weights[k] * signals[k]["score"] for k in weights if signals[k].get("score") is not None)
    # Clip to avoid false certainty at extremes
    fused_score = float(max(0.03, min(0.97, fused_score)))

    # --- Consensus conflict detection ---
    supporting_scores = [metadata["score"], frequency["score"], noise["score"]]
    supporting_avg = sum(supporting_scores) / len(supporting_scores)
    primary_score = ai_model.get("score", 0.5)

    # Conflict: primary and supporting signals point in opposite directions
    consensus_conflict = (
        model_available and
        abs(primary_score - supporting_avg) > 0.35 and
        not model_low_conf
    )

    # --- Verdict ---
    result_class, result_label = _score_to_verdict(fused_score)

    # --- Confidence percentage ---
    # Distance from 0.5 → how far from "uncertain" center
    # Scale: 0.5 distance → 0% extra confidence, 0.5 distance → 100%
    conf_distance = abs(fused_score - 0.5)
    confidence_pct = round(50 + conf_distance * 100, 1)

    return {
        "result": result_label,
        "result_class": result_class,
        "confidence": round(fused_score, 4),
        "confidence_pct": confidence_pct,
        "signals": signals,
        "filename": filename,
        "verdict": _verdict_text(signals, fused_score),
        "model_available": model_available,
        "consensus_conflict": consensus_conflict,
        "weights_used": {k: round(v, 3) for k, v in weights.items()},
    }


def _score_to_verdict(score: float) -> tuple[str, str]:
    for threshold, cls, label in _VERDICT_THRESHOLDS:
        if score > threshold:
            return cls, label
    return "real", "Real Photograph"


def _verdict_text(signals: dict, fused_score: float) -> list[str]:
    reasons = []

    ai_model = signals.get("ai_model", {})
    if "error" not in ai_model:
        s = ai_model.get("score", 0.5)
        lc = ai_model.get("low_confidence", False)
        if lc:
            reasons.append("AI classifier returned uncertain prediction")
        elif s > 0.70:
            reasons.append("trained AI detector strongly indicates synthetic origin")
        elif s > 0.55:
            reasons.append("trained AI detector suggests possible AI generation")
        elif s < 0.30:
            reasons.append("trained AI detector strongly indicates authentic origin")
        elif s < 0.45:
            reasons.append("trained AI detector suggests likely real photograph")

    meta = signals.get("metadata", {})
    if meta.get("ai_software_detected"):
        reasons.append("AI software signature detected in image metadata")
    elif not meta.get("has_exif"):
        if meta.get("format", "").upper() != "PNG":
            reasons.append("no camera EXIF metadata — common in AI-generated images")
    elif meta.get("has_gps"):
        reasons.append("GPS location data present — strongly indicates real photograph")
    elif meta.get("capture_fields_found", 0) >= 3:
        reasons.append(f"{meta['capture_fields_found']} camera capture fields detected")

    freq = signals.get("frequency", {})
    if freq.get("score", 0.5) > 0.65:
        reasons.append("frequency spectrum shows AI generation artifacts")
    elif freq.get("score", 0.5) < 0.40:
        reasons.append("frequency distribution follows natural 1/f² law")

    noise = signals.get("noise", {})
    if noise.get("score", 0.5) > 0.65:
        reasons.append("noise pattern is unnaturally smooth — typical of AI images")
    elif noise.get("score", 0.5) < 0.40:
        reasons.append("sensor noise characteristics consistent with real camera")

    if not reasons:
        if fused_score > 0.5:
            reasons.append("multiple weak signals collectively suggest AI generation")
        elif fused_score < 0.5:
            reasons.append("multiple weak signals collectively suggest real photograph")
        else:
            reasons.append("signals are inconclusive — cannot determine origin")

    return reasons
