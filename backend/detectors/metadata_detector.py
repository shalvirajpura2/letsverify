"""
Metadata Detector — EXIF/metadata forensics.

Real photographs from cameras almost always contain:
  - Camera make/model (from manufacturer)
  - Capture parameters: shutter speed, ISO, F-number, focal length
  - DateTime of capture (from camera clock)
  - Often: GPS coordinates, lens model

AI-generated images:
  - No EXIF at all (DALL-E, Midjourney web interface downloads)
  - Or stripped metadata (downloaded and re-uploaded)
  - NEVER have real GPS data (they weren't "taken" anywhere)
  - Sometimes have AI software signatures in the Software EXIF field

Special cases handled:
  - PNG: rarely has EXIF (even for real photos), so we reduce penalty
  - JPEG with no EXIF: strong AI signal (real phones/cameras always embed EXIF)
  - AI software signatures in EXIF: near-certain AI indicator
  - Social media stripped EXIF: legitimate real photos lose metadata on upload
    → We cannot treat "no EXIF" as definitive proof, only evidence
"""

from PIL import Image
from PIL.ExifTags import TAGS
import io

# Known AI software strings that appear in EXIF Software field
_AI_SOFTWARE_SIGNATURES = [
    "stable diffusion", "midjourney", "dall-e", "dall·e",
    "comfyui", "automatic1111", "novelai", "adobe firefly",
    "imagen", "dreamstudio", "invoke ai", "diffusers"
]

# Camera-related EXIF keys (lowercase for comparison)
_CAMERA_FIELDS = {
    "make", "model", "datetimeoriginal", "datetime",
    "exposuretime", "isospeedratings", "iso", "fnumber",
    "focallength", "flash", "meteringmode", "exposureprogram"
}

# Capture-quality fields that differentiate real captures from metadata stubs
_CAPTURE_FIELDS = {
    "exposuretime", "isospeedratings", "iso", "fnumber",
    "focallength", "exposureprogram"
}

# GPS tags
_GPS_FIELDS = {"gpsinfo", "gpslatitude", "gpslongitude", "gpsaltitude"}

# Lens fields
_LENS_FIELDS = {"lensmodel", "lensmake", "lensspecification"}


def analyze_metadata(image_bytes: bytes) -> dict:
    img = Image.open(io.BytesIO(image_bytes))
    fmt = img.format or "UNKNOWN"
    is_png = fmt.upper() == "PNG"

    # Try to extract EXIF data
    exif_data = None
    readable = {}
    try:
        raw_exif = img._getexif() if hasattr(img, "_getexif") else None
        if raw_exif:
            exif_data = raw_exif
            readable = {TAGS.get(k, str(k)).lower(): v
                        for k, v in raw_exif.items() if k in TAGS}
    except Exception:
        pass

    # Check for AI software signature first — near-certain indicator
    software = str(readable.get("software", "")).lower()
    for sig in _AI_SOFTWARE_SIGNATURES:
        if sig in software:
            return {
                "score": 0.95,
                "has_exif": True,
                "fields_found": 1,
                "camera_fields_found": 0,
                "capture_fields_found": 0,
                "has_gps": False,
                "has_lens": False,
                "ai_software_detected": True,
                "software_field": str(readable.get("software", "")),
                "format": fmt,
                "signal": f"AI software signature detected in metadata: {readable.get('software', '')}"
            }

    if not exif_data or not readable:
        # No EXIF at all
        if is_png:
            # PNGs rarely have EXIF even from cameras — less suspicious
            return {
                "score": 0.58,
                "has_exif": False,
                "fields_found": 0,
                "camera_fields_found": 0,
                "capture_fields_found": 0,
                "has_gps": False,
                "has_lens": False,
                "format": fmt,
                "signal": "PNG format — no EXIF (common for both real and AI)"
            }
        else:
            # JPEG/WEBP with no EXIF = strong AI or socially-stripped signal
            return {
                "score": 0.72,
                "has_exif": False,
                "fields_found": 0,
                "camera_fields_found": 0,
                "capture_fields_found": 0,
                "has_gps": False,
                "has_lens": False,
                "format": fmt,
                "signal": "no camera metadata — missing EXIF is common in AI images"
            }

    # Count fields
    camera_found = sum(1 for f in _CAMERA_FIELDS if f in readable)
    capture_found = sum(1 for f in _CAPTURE_FIELDS if f in readable)
    has_gps = any(f in readable for f in _GPS_FIELDS)
    has_lens = any(f in readable for f in _LENS_FIELDS)
    total_found = len(readable)

    # Score based on richness of metadata
    # Key insight: capture_fields are harder to fake and strongly indicate real camera
    if capture_found >= 4 and camera_found >= 5:
        base_score = 0.10  # Very strong camera evidence
    elif capture_found >= 3 and camera_found >= 3:
        base_score = 0.20
    elif capture_found >= 2:
        base_score = 0.32
    elif camera_found >= 2:
        base_score = 0.42
    elif camera_found >= 1:
        base_score = 0.50
    else:
        base_score = 0.60

    # GPS data: AI images are never taken anywhere — very strong real signal
    if has_gps:
        base_score = max(0.08, base_score - 0.15)

    # Lens data: almost exclusively from real cameras
    if has_lens:
        base_score = max(0.10, base_score - 0.08)

    score = round(base_score, 3)

    # Signal text
    details = []
    if camera_found >= 4:
        details.append(f"{camera_found} camera fields")
    if capture_found >= 3:
        details.append(f"{capture_found} capture fields")
    if has_gps:
        details.append("GPS data")
    if has_lens:
        details.append("lens data")

    if score < 0.25:
        signal = "rich camera metadata strongly indicates real photograph"
    elif score < 0.40:
        signal = f"camera metadata present ({', '.join(details) if details else f'{camera_found} fields'})"
    elif score < 0.55:
        signal = "partial metadata — some camera fields present"
    else:
        signal = "limited or absent camera metadata"

    return {
        "score": score,
        "has_exif": True,
        "fields_found": total_found,
        "camera_fields_found": camera_found,
        "capture_fields_found": capture_found,
        "has_gps": has_gps,
        "has_lens": has_lens,
        "format": fmt,
        "signal": signal
    }
