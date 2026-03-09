import asyncio
import logging
from detectors.metadata_detector import analyze_metadata
from detectors.frequency_detector import analyze_frequency
from detectors.noise_detector import analyze_noise
from detectors.ai_detector import analyze_ai_model
from detectors.clip_detector import analyze_clip
from detectors.jpeg_detector import analyze_jpeg

logger = logging.getLogger(__name__)

_BASE_WEIGHTS = {
    "ai_model":  0.42,
    "clip":      0.12,
    "jpeg":      0.08,
    "metadata":  0.12,
    "frequency": 0.14,
    "noise":     0.12,
}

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
        ai_model, clip, jpeg, metadata, frequency, noise = await asyncio.gather(
            loop.run_in_executor(None, analyze_ai_model, image_bytes),
            loop.run_in_executor(None, analyze_clip, image_bytes),
            loop.run_in_executor(None, analyze_jpeg, image_bytes),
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
        "clip":      clip,
        "jpeg":      jpeg,
        "metadata":  metadata,
        "frequency": frequency,
        "noise":     noise,
    }

    weights = dict(_BASE_WEIGHTS)
    model_available = "error" not in ai_model
    model_low_conf = ai_model.get("low_confidence", False)
    model_disagreement = ai_model.get("model_disagreement", 0.0)
    clip_available = "error" not in clip
    jpeg_available = "error" not in jpeg

    if not model_available:
        extra = weights["ai_model"] / 5
        weights["ai_model"] = 0.0
        for k in ["clip", "jpeg", "metadata", "frequency", "noise"]:
            weights[k] += extra
    elif model_low_conf or model_disagreement > 0.3:
        reduction = weights["ai_model"] * 0.35
        extra = reduction / 5
        weights["ai_model"] -= reduction
        for k in ["clip", "jpeg", "metadata", "frequency", "noise"]:
            weights[k] += extra

    if not clip_available:
        extra = weights["clip"] / 4
        weights["clip"] = 0.0
        for k in ["ai_model", "frequency", "noise", "metadata"]:
            weights[k] += extra

    if not jpeg_available:
        extra = weights["jpeg"] / 4
        weights["jpeg"] = 0.0
        for k in ["ai_model", "frequency", "noise", "metadata"]:
            weights[k] += extra

    if metadata.get("ai_software_detected", False):
        metadata_boost = 0.12
        weights["metadata"] = min(0.35, weights["metadata"] + metadata_boost)

    if metadata.get("has_gps") or metadata.get("capture_fields_found", 0) >= 4:
        weights["metadata"] = min(0.30, weights["metadata"] + 0.08)

    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}

    fused_score = 0.0
    for k in weights:
        sig_score = signals[k].get("score")
        if sig_score is not None:
            fused_score += weights[k] * sig_score

    fused_score = float(max(0.02, min(0.98, fused_score)))

    supporting_scores = [metadata["score"], frequency["score"], noise["score"]]
    if clip_available:
        supporting_scores.append(clip["score"])
    if jpeg_available:
        supporting_scores.append(jpeg["score"])
    supporting_avg = sum(supporting_scores) / len(supporting_scores)
    primary_score = ai_model.get("score", 0.5)

    consensus_conflict = (
        model_available and
        abs(primary_score - supporting_avg) > 0.30 and
        not model_low_conf
    )

    result_class, result_label = _score_to_verdict(fused_score)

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
        dis = ai_model.get("model_disagreement", 0.0)
        if lc:
            reasons.append("AI classifier returned uncertain prediction")
        elif dis > 0.3:
            reasons.append("ensemble models show significant disagreement")
        elif s > 0.72:
            reasons.append("AI model ensemble strongly indicates synthetic origin")
        elif s > 0.55:
            reasons.append("AI model ensemble suggests possible AI generation")
        elif s < 0.28:
            reasons.append("AI model ensemble strongly indicates authentic origin")
        elif s < 0.45:
            reasons.append("AI model ensemble suggests likely real photograph")

    clip = signals.get("clip", {})
    if "error" not in clip:
        s = clip.get("score", 0.5)
        if s > 0.65:
            reasons.append("CLIP analysis detects semantic inconsistencies")
        elif s < 0.35:
            reasons.append("CLIP analysis shows consistent visual semantics")

    jpeg = signals.get("jpeg", {})
    if "error" not in jpeg:
        s = jpeg.get("score", 0.5)
        if s > 0.65:
            reasons.append("JPEG analysis reveals unusual compression patterns")
        elif s < 0.35:
            reasons.append("JPEG artifacts consistent with camera compression")

    meta = signals.get("metadata", {})
    if meta.get("ai_software_detected"):
        reasons.append("AI software signature detected in metadata")
    elif not meta.get("has_exif"):
        if meta.get("format", "").upper() != "PNG":
            reasons.append("no camera EXIF metadata present")
    elif meta.get("has_gps"):
        reasons.append("GPS location data indicates real photograph")
    elif meta.get("capture_fields_found", 0) >= 3:
        reasons.append(f"{meta['capture_fields_found']} camera fields detected")

    freq = signals.get("frequency", {})
    if freq.get("score", 0.5) > 0.65:
        reasons.append("frequency spectrum shows AI artifacts")
    elif freq.get("score", 0.5) < 0.38:
        reasons.append("natural frequency distribution detected")

    noise = signals.get("noise", {})
    if noise.get("score", 0.5) > 0.65:
        reasons.append("noise pattern suggests AI generation")
    elif noise.get("score", 0.5) < 0.38:
        reasons.append("natural camera noise signature present")

    if not reasons:
        if fused_score > 0.5:
            reasons.append("combined signals suggest AI generation")
        elif fused_score < 0.5:
            reasons.append("combined signals suggest real photograph")
        else:
            reasons.append("signals are inconclusive")

    return reasons
