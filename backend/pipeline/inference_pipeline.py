import asyncio
import logging
from time import perf_counter
from detectors.metadata_detector import analyze_metadata
from detectors.frequency_detector import analyze_frequency
from detectors.noise_detector import analyze_noise
from detectors.ai_detector import analyze_ai_model
from detectors.clip_detector import analyze_clip
from detectors.jpeg_detector import analyze_jpeg
from detectors.ela_detector import analyze_ela
from detectors.face_detector import analyze_face
from detectors.color_detector import analyze_color
from detectors.edge_detector import analyze_edges
from detectors.texture_detector import analyze_texture
from detectors.lighting_detector import analyze_lighting
from detectors.c2pa_detector import analyze_c2pa
from detectors.watermark_detector import analyze_watermarks

logger = logging.getLogger(__name__)

_BASE_WEIGHTS = {
    "ai_model":  0.24,
    "ela":       0.10,
    "face":      0.08,
    "color":     0.06,
    "edge":      0.06,
    "texture":   0.06,
    "lighting":  0.05,
    "clip":      0.05,
    "jpeg":      0.04,
    "metadata":  0.05,
    "frequency": 0.04,
    "noise":     0.02,
    "c2pa":      0.08,
    "watermark": 0.07,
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

_DETECTORS = (
    ("ai_model", analyze_ai_model),
    ("ela", analyze_ela),
    ("face", analyze_face),
    ("color", analyze_color),
    ("edge", analyze_edges),
    ("texture", analyze_texture),
    ("lighting", analyze_lighting),
    ("clip", analyze_clip),
    ("jpeg", analyze_jpeg),
    ("metadata", analyze_metadata),
    ("frequency", analyze_frequency),
    ("noise", analyze_noise),
    ("c2pa", analyze_c2pa),
    ("watermark", analyze_watermarks),
)


async def run_pipeline(image_bytes: bytes, filename: str) -> dict:
    loop = asyncio.get_event_loop()

    try:
        start_time = perf_counter()
        results = await asyncio.gather(
            *[
                loop.run_in_executor(None, _run_detector_timed, detector_name, detector_fn, image_bytes)
                for detector_name, detector_fn in _DETECTORS
            ]
        )
        pipeline_time_ms = round((perf_counter() - start_time) * 1000, 1)
    except Exception as e:
        logger.error(f"pipeline error for {filename}: {e}")
        return {
            "result": "error", "result_class": "error",
            "confidence": 0.0, "confidence_pct": 0.0,
            "signals": {}, "filename": filename,
            "verdict": ["analysis failed"], "error": str(e)
        }

    signals = {detector_name: detector_result for detector_name, detector_result, _ in results}
    detector_timings_ms = {detector_name: timing_ms for detector_name, _, timing_ms in results}
    ai_model = signals["ai_model"]
    ela = signals["ela"]
    face = signals["face"]
    color = signals["color"]
    edge = signals["edge"]
    texture = signals["texture"]
    lighting = signals["lighting"]
    clip = signals["clip"]
    jpeg = signals["jpeg"]
    metadata = signals["metadata"]
    frequency = signals["frequency"]
    noise = signals["noise"]
    c2pa = signals["c2pa"]
    watermark = signals["watermark"]

    weights = dict(_BASE_WEIGHTS)
    
    model_available = "error" not in ai_model
    model_low_conf = ai_model.get("low_confidence", False)
    has_face = face.get("has_face", False)
    
    if not model_available:
        extra = weights["ai_model"] / 11
        weights["ai_model"] = 0.0
        for k in weights:
            if k != "ai_model":
                weights[k] += extra
    elif model_low_conf:
        reduction = weights["ai_model"] * 0.30
        extra = reduction / 11
        weights["ai_model"] -= reduction
        for k in weights:
            if k != "ai_model":
                weights[k] += extra
    
    if has_face:
        weights["face"] = min(0.18, weights["face"] + 0.08)
    else:
        face_weight = weights["face"]
        weights["face"] = 0.0
        for k in ["ela", "texture", "color", "edge"]:
            weights[k] += face_weight / 4
    
    for detector in ["ela", "clip", "jpeg", "color", "edge", "texture", "lighting"]:
        if "error" in signals.get(detector, {}):
            extra = weights[detector] / 10
            weights[detector] = 0.0
            for k in weights:
                if k != detector and weights[k] > 0:
                    weights[k] += extra
    
    if metadata.get("ai_software_detected", False):
        weights["metadata"] = min(0.25, weights["metadata"] + 0.15)
    
    if metadata.get("has_gps") or metadata.get("capture_fields_found", 0) >= 4:
        weights["metadata"] = min(0.20, weights["metadata"] + 0.10)
    
    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}
    
    # CONFIDENCE-WEIGHTED FUSION
    # Signals with confident scores (far from 0.5) get boosted weight
    confidence_boost = {}
    for k in weights:
        sig = signals.get(k, {})
        sig_score = sig.get("score")
        if sig_score is not None:
            # How far from uncertain (0.5)
            confidence = abs(sig_score - 0.5) * 2  # 0 to 1
            # Boost confident signals, reduce uncertain ones
            if confidence > 0.4:
                confidence_boost[k] = 1.0 + confidence * 0.5  # up to 1.5x
            elif confidence < 0.15:
                confidence_boost[k] = 0.6  # reduce uncertain signals
            else:
                confidence_boost[k] = 1.0
        else:
            confidence_boost[k] = 1.0
    
    # Apply confidence boost to weights
    boosted_weights = {k: v * confidence_boost.get(k, 1.0) for k, v in weights.items()}
    boost_total = sum(boosted_weights.values())
    if boost_total > 0:
        boosted_weights = {k: v / boost_total for k, v in boosted_weights.items()}
    
    fused_score = 0.0
    active_signals = 0
    for k, w in boosted_weights.items():
        sig = signals.get(k, {})
        sig_score = sig.get("score")
        if sig_score is not None and w > 0:
            fused_score += w * sig_score
            active_signals += 1
    
    # ANCHOR LOGIC: When AI model is confident and forensics are uncertain
    ai_score = ai_model.get("score", 0.5)
    ai_confident = not model_low_conf and abs(ai_score - 0.5) > 0.25
    
    if ai_confident and model_available:
        # Calculate forensic average
        forensic_scores_for_anchor = []
        for k in ["ela", "texture", "edge", "color", "lighting", "frequency"]:
            sig = signals.get(k, {})
            if "error" not in sig and sig.get("score") is not None:
                forensic_scores_for_anchor.append(sig["score"])
        
        if forensic_scores_for_anchor:
            forensic_avg = sum(forensic_scores_for_anchor) / len(forensic_scores_for_anchor)
            forensic_confident = abs(forensic_avg - 0.5) > 0.15
            
            # If forensics are uncertain but AI model is confident, anchor to AI model
            if not forensic_confident:
                # Blend more toward AI model (70% AI, 30% fused)
                fused_score = 0.7 * ai_score + 0.3 * fused_score
            # If both agree, boost confidence
            elif (ai_score > 0.5 and forensic_avg > 0.5) or (ai_score < 0.5 and forensic_avg < 0.5):
                # Both point same direction - boost
                avg_direction = (ai_score + forensic_avg) / 2
                fused_score = 0.4 * avg_direction + 0.6 * fused_score
    
    fused_score = float(max(0.02, min(0.98, fused_score)))
    
    forensic_scores = []
    for k in ["ela", "frequency", "noise", "jpeg", "texture", "edge", "color", "lighting"]:
        sig = signals.get(k, {})
        if "error" not in sig and sig.get("score") is not None:
            forensic_scores.append(sig["score"])
    
    if forensic_scores:
        forensic_avg = sum(forensic_scores) / len(forensic_scores)
        primary_score = ai_model.get("score", 0.5)
        
        consensus_conflict = (
            model_available and
            abs(primary_score - forensic_avg) > 0.28 and
            not model_low_conf
        )
    else:
        consensus_conflict = False
    
    result_class, result_label = _score_to_verdict(fused_score)
    
    conf_distance = abs(fused_score - 0.5)
    confidence_pct = round(50 + conf_distance * 100, 1)
    confidence_band = _confidence_band(conf_distance)
    signal_agreement = _signal_agreement(consensus_conflict, model_low_conf, primary_score if forensic_scores else 0.5, forensic_avg if forensic_scores else 0.5)
    reliability_band, warnings = _reliability_band(
        model_available=model_available,
        model_low_conf=model_low_conf,
        consensus_conflict=consensus_conflict,
        active_signals=active_signals,
        total_signals=len(weights),
    )
    evidence_summary = _evidence_summary(signals, fused_score)
    assessment_summary = _assessment_summary(result_class, confidence_band, reliability_band)
    
    return {
        "result": result_label,
        "result_class": result_class,
        "confidence": round(fused_score, 4),
        "confidence_pct": confidence_pct,
        "confidence_band": confidence_band,
        "signals": signals,
        "filename": filename,
        "verdict": _verdict_text(signals, fused_score),
        "assessment_summary": assessment_summary,
        "evidence_summary": evidence_summary,
        "model_available": model_available,
        "consensus_conflict": consensus_conflict,
        "signal_agreement": signal_agreement,
        "reliability_band": reliability_band,
        "warnings": warnings,
        "active_detectors": active_signals,
        "has_face": has_face,
        "weights_used": {k: round(v, 3) for k, v in weights.items()},
        "detector_timings_ms": detector_timings_ms,
        "pipeline_time_ms": pipeline_time_ms,
    }


def _run_detector_timed(detector_name: str, detector_fn, image_bytes: bytes) -> tuple[str, dict, float]:
    start_time = perf_counter()
    result = detector_fn(image_bytes)
    duration_ms = round((perf_counter() - start_time) * 1000, 1)
    logger.info("detector=%s duration_ms=%.1f", detector_name, duration_ms)
    return detector_name, result, duration_ms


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
            reasons.append("AI model ensemble shows uncertainty")
        elif s > 0.72:
            reasons.append("AI models strongly indicate synthetic origin")
        elif s > 0.55:
            reasons.append("AI models suggest possible generation")
        elif s < 0.28:
            reasons.append("AI models strongly indicate authentic photo")
        elif s < 0.45:
            reasons.append("AI models suggest real photograph")

    ela = signals.get("ela", {})
    if "error" not in ela:
        s = ela.get("score", 0.5)
        if s > 0.62:
            reasons.append("ELA reveals manipulation artifacts")
        elif s < 0.35:
            reasons.append("ELA shows uniform compression")

    face = signals.get("face", {})
    if face.get("has_face") and "error" not in face:
        s = face.get("score", 0.5)
        if s > 0.65:
            reasons.append("face analysis detects AI anomalies")
        elif s < 0.35:
            reasons.append("face appears anatomically natural")

    color = signals.get("color", {})
    if "error" not in color:
        s = color.get("score", 0.5)
        if s > 0.62:
            reasons.append("unnatural color distribution detected")
        elif s < 0.35:
            reasons.append("natural color characteristics")

    edge = signals.get("edge", {})
    if "error" not in edge:
        s = edge.get("score", 0.5)
        if s > 0.62:
            reasons.append("edge inconsistencies detected")
        elif s < 0.35:
            reasons.append("natural edge coherence")

    texture = signals.get("texture", {})
    if "error" not in texture:
        s = texture.get("score", 0.5)
        if s > 0.62:
            reasons.append("texture repetition patterns found")
        elif s < 0.35:
            reasons.append("natural texture variation")

    lighting = signals.get("lighting", {})
    if "error" not in lighting:
        s = lighting.get("score", 0.5)
        if s > 0.62:
            reasons.append("lighting inconsistencies detected")
        elif s < 0.35:
            reasons.append("consistent natural lighting")

    meta = signals.get("metadata", {})
    if meta.get("ai_software_detected"):
        reasons.append("AI software signature in metadata")
    elif meta.get("has_gps"):
        reasons.append("GPS data indicates real photograph")
    elif meta.get("capture_fields_found", 0) >= 3:
        reasons.append(f"{meta['capture_fields_found']} camera fields found")
    elif not meta.get("has_exif") and meta.get("format", "").upper() != "PNG":
        reasons.append("missing camera EXIF data")

    freq = signals.get("frequency", {})
    if freq.get("score", 0.5) > 0.62:
        reasons.append("AI frequency artifacts detected")
    elif freq.get("score", 0.5) < 0.35:
        reasons.append("natural frequency spectrum")

    noise = signals.get("noise", {})
    if noise.get("score", 0.5) > 0.65:
        reasons.append("synthetic noise pattern")
    elif noise.get("score", 0.5) < 0.35:
        reasons.append("natural sensor noise")

    if not reasons:
        if fused_score > 0.5:
            reasons.append("multiple signals suggest AI generation")
        elif fused_score < 0.5:
            reasons.append("multiple signals suggest real photograph")
        else:
            reasons.append("analysis inconclusive")

    return reasons[:6]


def _signal_agreement(consensus_conflict: bool, model_low_conf: bool, primary_score: float, forensic_avg: float) -> str:
    if consensus_conflict:
        return "weak"
    if model_low_conf:
        return "mixed"
    if abs(primary_score - forensic_avg) <= 0.14:
        return "strong"
    return "mixed"


def _confidence_band(conf_distance: float) -> str:
    if conf_distance >= 0.34:
        return "high"
    if conf_distance >= 0.2:
        return "medium"
    return "low"


def _reliability_band(
    model_available: bool,
    model_low_conf: bool,
    consensus_conflict: bool,
    active_signals: int,
    total_signals: int,
) -> tuple[str, list[str]]:
    warnings = []
    active_ratio = active_signals / total_signals if total_signals else 0.0

    if not model_available:
        warnings.append("AI model ensemble unavailable")
    elif model_low_conf:
        warnings.append("AI model ensemble reported low confidence")

    if consensus_conflict:
        warnings.append("Detectors produced conflicting signals")

    if active_ratio < 0.65:
        warnings.append("Several detectors were unavailable during analysis")

    if not warnings:
        return "high", []
    if consensus_conflict or active_ratio < 0.5:
        return "low", warnings
    return "medium", warnings


def _assessment_summary(result_class: str, confidence_band: str, reliability_band: str) -> str:
    confidence_text = {
        "high": "high-confidence",
        "medium": "moderate-confidence",
        "low": "low-confidence",
    }[confidence_band]
    reliability_text = {
        "high": "high-reliability",
        "medium": "moderate-reliability",
        "low": "reduced-reliability",
    }[reliability_band]

    if result_class in {"ai_generated", "likely_ai", "possibly_ai"}:
        return f"This image is assessed as likely synthetic with {confidence_text} evidence and {reliability_text} analysis conditions."
    if result_class in {"real", "likely_real", "possibly_real"}:
        return f"This image is assessed as likely camera-captured with {confidence_text} evidence and {reliability_text} analysis conditions."
    return f"This image remains inconclusive under {confidence_text} evidence and {reliability_text} analysis conditions."


def _evidence_summary(signals: dict, fused_score: float) -> list[str]:
    evidence = []
    verdict_items = _verdict_text(signals, fused_score)

    if verdict_items:
        evidence.append(verdict_items[0])

    ai_model = signals.get("ai_model", {})
    if ai_model.get("low_confidence"):
        evidence.append("Primary AI ensemble reported uncertainty")

    metadata = signals.get("metadata", {})
    if metadata.get("ai_software_detected"):
        evidence.append("Metadata contains software markers associated with AI generation")
    elif metadata.get("has_gps"):
        evidence.append("Metadata contains location information consistent with camera capture")

    c2pa = signals.get("c2pa", {})
    if c2pa.get("strong_provenance"):
        evidence.append("Content provenance markers support authentic capture history")

    if fused_score > 0.5 and "natural sensor noise" in verdict_items:
        evidence.append("Some forensic signals still resemble natural camera capture")
    elif fused_score < 0.5 and "AI frequency artifacts detected" in verdict_items:
        evidence.append("Some forensic signals still resemble synthetic generation")

    if not evidence:
        evidence.append("Available forensic signals were not strong enough to produce a clear explanation")

    unique_evidence = []
    for item in evidence:
        if item not in unique_evidence:
            unique_evidence.append(item)

    return unique_evidence[:4]
