"""
C2PA (Content Credentials) Detector
Checks for Content Authenticity Initiative provenance data.
Industry standard used by Adobe, Microsoft, BBC, NYT.
"""

import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS
import io
import struct
import hashlib


def _analyze_c2pa_internal(image: Image.Image, image_bytes: bytes = None) -> dict:
    """
    Analyze image for C2PA/Content Credentials markers.
    
    C2PA stores provenance in:
    1. JUMBF boxes (JPEG/PNG)
    2. XMP metadata with c2pa namespace
    3. Manifest store with cryptographic signatures
    """
    try:
        results = {
            "has_c2pa": False,
            "has_content_credentials": False,
            "has_manifest": False,
            "provenance_score": 0.5,
            "details": {}
        }
        
        # Check XMP for C2PA namespace
        xmp_result = _check_xmp_c2pa(image)
        results["details"]["xmp_c2pa"] = xmp_result
        
        # Check for JUMBF boxes (C2PA container)
        if image_bytes:
            jumbf_result = _check_jumbf_boxes(image_bytes)
            results["details"]["jumbf"] = jumbf_result
            if jumbf_result.get("found"):
                results["has_c2pa"] = True
                results["has_manifest"] = True
        
        # Check for Adobe Content Credentials
        adobe_result = _check_adobe_credentials(image)
        results["details"]["adobe_credentials"] = adobe_result
        if adobe_result.get("found"):
            results["has_content_credentials"] = True
        
        # Check for CAI (Content Authenticity Initiative) markers
        cai_result = _check_cai_markers(image)
        results["details"]["cai_markers"] = cai_result
        
        # Check software signatures
        software_result = _check_software_signatures(image)
        results["details"]["software"] = software_result
        
        # Calculate provenance score
        # High score = likely real camera/authenticated
        # Low score = no provenance (could be AI)
        score = 0.5  # Neutral baseline
        
        if results["has_c2pa"]:
            score += 0.3  # Strong indicator of authenticity
        if results["has_content_credentials"]:
            score += 0.2
        if results["has_manifest"]:
            score += 0.1
        if xmp_result.get("has_history"):
            score += 0.1
        if software_result.get("known_camera"):
            score += 0.15
        if software_result.get("ai_generator"):
            score -= 0.3  # AI tool detected
            
        results["provenance_score"] = min(1.0, max(0.0, score))
        
        # Determine verdict
        if results["provenance_score"] >= 0.7:
            results["verdict"] = "authenticated"
        elif results["provenance_score"] <= 0.3:
            results["verdict"] = "no_provenance"
        else:
            results["verdict"] = "partial"
            
        return results
        
    except Exception as e:
        return {
            "has_c2pa": False,
            "provenance_score": 0.5,
            "error": str(e)
        }


def _check_xmp_c2pa(image: Image.Image) -> dict:
    """Check XMP metadata for C2PA namespace markers."""
    result = {
        "found": False,
        "has_history": False,
        "namespaces": []
    }
    
    try:
        # Check for XMP in image info
        xmp_data = None
        if hasattr(image, 'info'):
            xmp_data = image.info.get('XML:com.adobe.xmp') or image.info.get('xmp')
        
        if xmp_data:
            xmp_str = xmp_data if isinstance(xmp_data, str) else xmp_data.decode('utf-8', errors='ignore')
            
            # Check for C2PA namespace
            if 'c2pa' in xmp_str.lower() or 'contentauthenticity' in xmp_str.lower():
                result["found"] = True
                result["namespaces"].append("c2pa")
            
            # Check for CAI namespace
            if 'cai' in xmp_str.lower():
                result["namespaces"].append("cai")
            
            # Check for edit history
            if 'photoshop:History' in xmp_str or 'xmpMM:History' in xmp_str:
                result["has_history"] = True
                
            # Check for document ID (indicates editing)
            if 'xmpMM:DocumentID' in xmp_str:
                result["has_history"] = True
                
    except Exception:
        pass
    
    return result


def _check_jumbf_boxes(image_bytes: bytes) -> dict:
    """
    Check for JUMBF (JPEG Universal Metadata Box Format) boxes.
    C2PA stores manifests in JUMBF superboxes.
    """
    result = {
        "found": False,
        "box_count": 0,
        "c2pa_manifest": False
    }
    
    try:
        # JUMBF box type signatures
        JUMBF_SIGNATURE = b'jumb'
        C2PA_SIGNATURE = b'c2pa'
        C2MA_SIGNATURE = b'c2ma'  # C2PA manifest
        
        data = image_bytes
        pos = 0
        
        while pos < len(data) - 8:
            # Look for JUMBF markers
            if data[pos:pos+4] == JUMBF_SIGNATURE:
                result["found"] = True
                result["box_count"] += 1
                
            # Check for C2PA specific boxes
            if data[pos:pos+4] == C2PA_SIGNATURE or data[pos:pos+4] == C2MA_SIGNATURE:
                result["c2pa_manifest"] = True
                result["found"] = True
                
            pos += 1
            
            # Limit search to first 100KB for performance
            if pos > 100000:
                break
                
    except Exception:
        pass
    
    return result


def _check_adobe_credentials(image: Image.Image) -> dict:
    """Check for Adobe Content Credentials markers."""
    result = {
        "found": False,
        "cr_tool": None
    }
    
    try:
        if hasattr(image, 'info'):
            info = image.info
            
            # Check for Adobe markers
            for key, value in info.items():
                key_str = str(key).lower()
                val_str = str(value).lower() if value else ""
                
                if 'adobe' in key_str or 'photoshop' in key_str:
                    if 'content credentials' in val_str or 'content authenticity' in val_str:
                        result["found"] = True
                        
                if 'contentcredentials' in key_str or 'cr:' in key_str:
                    result["found"] = True
                    
    except Exception:
        pass
    
    return result


def _check_cai_markers(image: Image.Image) -> dict:
    """Check for Content Authenticity Initiative markers."""
    result = {
        "found": False,
        "assertions": []
    }
    
    try:
        if hasattr(image, 'info'):
            info_str = str(image.info).lower()
            
            # CAI assertion types
            cai_markers = [
                'c2pa.actions',
                'c2pa.ingredient',
                'stds.schema-org.CreativeWork',
                'c2pa.thumbnail',
                'cai.claim'
            ]
            
            for marker in cai_markers:
                if marker.lower() in info_str:
                    result["found"] = True
                    result["assertions"].append(marker)
                    
    except Exception:
        pass
    
    return result


def _check_software_signatures(image: Image.Image) -> dict:
    """Check software field for known cameras vs AI generators."""
    result = {
        "software": None,
        "known_camera": False,
        "ai_generator": False
    }
    
    # Known camera manufacturers
    CAMERA_SIGNATURES = [
        'canon', 'nikon', 'sony', 'fuji', 'panasonic', 'olympus',
        'leica', 'pentax', 'hasselblad', 'phase one', 'samsung',
        'apple', 'google pixel', 'huawei', 'xiaomi', 'oppo', 'vivo'
    ]
    
    # Known AI generators
    AI_SIGNATURES = [
        'midjourney', 'dall-e', 'dalle', 'stable diffusion', 'sd ',
        'novelai', 'leonardo', 'firefly', 'imagen', 'bing image',
        'copilot', 'gemini', 'ideogram', 'flux', 'playground',
        'comfyui', 'automatic1111', 'invoke ai', 'diffusers'
    ]
    
    try:
        # Get software from EXIF
        exif = image._getexif() if hasattr(image, '_getexif') else None
        if exif:
            for tag_id, value in exif.items():
                tag = TAGS.get(tag_id, tag_id)
                if tag == 'Software' and value:
                    result["software"] = str(value)
                    break
        
        # Also check image.info
        if not result["software"] and hasattr(image, 'info'):
            result["software"] = image.info.get('Software') or image.info.get('software')
        
        if result["software"]:
            sw_lower = result["software"].lower()
            
            # Check for camera
            for cam in CAMERA_SIGNATURES:
                if cam in sw_lower:
                    result["known_camera"] = True
                    break
            
            # Check for AI generator
            for ai in AI_SIGNATURES:
                if ai in sw_lower:
                    result["ai_generator"] = True
                    break
                    
    except Exception:
        pass
    
    return result


def get_c2pa_score(image: Image.Image, image_bytes: bytes = None) -> tuple:
    """
    Get C2PA/provenance score for the pipeline.
    
    Returns:
        (ai_probability, sub_scores)
        - High provenance = low AI probability
        - No provenance = higher AI probability (but not conclusive)
    """
    results = _analyze_c2pa_internal(image, image_bytes)
    
    # Invert provenance score for AI probability
    # Good provenance = likely real = low AI score
    provenance = results.get("provenance_score", 0.5)
    ai_probability = 1.0 - provenance
    
    sub_scores = {
        "provenance": provenance,
        "has_c2pa": 1.0 if results.get("has_c2pa") else 0.0,
        "has_credentials": 1.0 if results.get("has_content_credentials") else 0.0,
        "has_manifest": 1.0 if results.get("has_manifest") else 0.0,
        "verdict": results.get("verdict", "unknown")
    }
    
    # Check for AI generator in software
    if results.get("details", {}).get("software", {}).get("ai_generator"):
        ai_probability = 0.95  # Strong AI indicator
        sub_scores["ai_software_detected"] = True
    
    return ai_probability, sub_scores


def analyze_c2pa(image_bytes: bytes) -> dict:
    """
    Main entry point for C2PA analysis.
    Takes raw image bytes, returns dict with score for pipeline integration.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        ai_probability, sub_scores = get_c2pa_score(image, image_bytes)
        
        return {
            "score": ai_probability,
            "has_c2pa": sub_scores.get("has_c2pa", 0.0) > 0,
            "has_credentials": sub_scores.get("has_credentials", 0.0) > 0,
            "provenance": sub_scores.get("provenance", 0.5),
            "verdict": sub_scores.get("verdict", "unknown"),
            "ai_software_detected": sub_scores.get("ai_software_detected", False),
            "sub_scores": sub_scores
        }
    except Exception as e:
        return {
            "score": 0.5,
            "error": str(e)
        }
