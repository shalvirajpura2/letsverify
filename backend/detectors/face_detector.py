import numpy as np
from PIL import Image
import io
import cv2

_ANALYSIS_SIZE = 512
_face_cascade = None
_eye_cascade = None


def _load_cascades():
    global _face_cascade, _eye_cascade
    if _face_cascade is None:
        _face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        _eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    return _face_cascade, _eye_cascade


def analyze_face(image_bytes: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        if img.width < 64 or img.height < 64:
            return {"score": 0.5, "signal": "image too small", "low_confidence": True, "faces_found": 0}
        
        img_resized = img.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.LANCZOS)
        arr = np.array(img_resized, dtype=np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        
        face_cascade, eye_cascade = _load_cascades()
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
        
        if len(faces) == 0:
            return {
                "score": 0.5,
                "faces_found": 0,
                "signal": "no faces detected - skipping face analysis",
                "low_confidence": True,
                "has_face": False
            }
        
        face_scores = []
        face_details = []
        
        for (x, y, w, h) in faces[:3]:
            face_region = arr[y:y+h, x:x+w]
            face_gray = gray[y:y+h, x:x+w]
            
            symmetry_score = _analyze_symmetry(face_region)
            
            skin_score = _analyze_skin_texture(face_region)
            
            eye_score = _analyze_eyes(face_gray, eye_cascade, w, h)
            
            edge_score = _analyze_face_edges(face_gray)
            
            proportion_score = _analyze_proportions(face_gray, eye_cascade)
            
            face_sub = {
                "symmetry": symmetry_score,
                "skin_texture": skin_score,
                "eye_quality": eye_score,
                "edge_quality": edge_score,
                "proportions": proportion_score
            }
            
            weights = {
                "symmetry": 0.18,
                "skin_texture": 0.28,
                "eye_quality": 0.22,
                "edge_quality": 0.18,
                "proportions": 0.14
            }
            face_total = sum(weights[k] * face_sub[k] for k in weights)
            face_scores.append(face_total)
            face_details.append(face_sub)
        
        final_score = np.mean(face_scores)
        
        if final_score > 0.68:
            signal = "face analysis strongly suggests AI generation"
        elif final_score > 0.55:
            signal = "face shows some AI indicators"
        elif final_score < 0.32:
            signal = "face appears natural and authentic"
        elif final_score < 0.42:
            signal = "face analysis suggests real photograph"
        else:
            signal = "face analysis inconclusive"
        
        return {
            "score": round(float(final_score), 4),
            "faces_found": len(faces),
            "has_face": True,
            "face_scores": [round(s, 3) for s in face_scores],
            "primary_face_details": {k: round(v, 3) for k, v in face_details[0].items()} if face_details else {},
            "signal": signal,
            "low_confidence": 0.4 < final_score < 0.6
        }
    
    except Exception as e:
        return {
            "score": 0.5,
            "faces_found": 0,
            "has_face": False,
            "signal": "face analysis failed",
            "low_confidence": True,
            "error": str(e)
        }


def _analyze_symmetry(face_region):
    h, w = face_region.shape[:2]
    left_half = face_region[:, :w//2]
    right_half = face_region[:, w//2:]
    right_flipped = cv2.flip(right_half, 1)
    
    min_w = min(left_half.shape[1], right_flipped.shape[1])
    left_half = left_half[:, :min_w]
    right_flipped = right_flipped[:, :min_w]
    
    diff = np.abs(left_half.astype(float) - right_flipped.astype(float))
    symmetry_error = np.mean(diff) / 255.0
    
    if symmetry_error < 0.08:
        return 0.72
    elif symmetry_error < 0.12:
        return 0.55
    elif symmetry_error < 0.18:
        return 0.40
    else:
        return 0.25


def _analyze_skin_texture(face_region):
    if len(face_region.shape) == 3:
        gray = cv2.cvtColor(face_region, cv2.COLOR_RGB2GRAY)
    else:
        gray = face_region
    
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_std = np.std(laplacian)
    
    h, w = gray.shape
    center_y, center_x = h // 2, w // 2
    cheek_size = min(h, w) // 4
    
    left_cheek = gray[center_y:center_y+cheek_size, center_x-cheek_size:center_x]
    right_cheek = gray[center_y:center_y+cheek_size, center_x:center_x+cheek_size]
    
    if left_cheek.size > 0 and right_cheek.size > 0:
        left_var = np.var(left_cheek)
        right_var = np.var(right_cheek)
        local_vars = [left_var, right_var]
        texture_cv = np.std(local_vars) / (np.mean(local_vars) + 1e-8)
    else:
        texture_cv = 0.5
    
    if lap_std < 8:
        base_score = 0.80
    elif lap_std < 15:
        base_score = 0.60
    elif lap_std < 25:
        base_score = 0.40
    else:
        base_score = 0.25
    
    if texture_cv < 0.15:
        base_score = min(base_score + 0.15, 0.85)
    
    return base_score


def _analyze_eyes(face_gray, eye_cascade, face_w, face_h):
    eyes = eye_cascade.detectMultiScale(face_gray, scaleFactor=1.1, minNeighbors=5, minSize=(15, 15))
    
    if len(eyes) < 2:
        return 0.60
    
    eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
    
    (ex1, ey1, ew1, eh1), (ex2, ey2, ew2, eh2) = eyes[0], eyes[1]
    
    size_ratio = min(ew1*eh1, ew2*eh2) / (max(ew1*eh1, ew2*eh2) + 1e-8)
    
    y_diff = abs(ey1 + eh1/2 - ey2 - eh2/2) / face_h
    
    eye1 = face_gray[ey1:ey1+eh1, ex1:ex1+ew1]
    eye2 = face_gray[ey2:ey2+eh2, ex2:ex2+ew2]
    
    if eye1.size > 0 and eye2.size > 0:
        brightness_diff = abs(np.mean(eye1) - np.mean(eye2)) / 255.0
    else:
        brightness_diff = 0.1
    
    score = 0.3
    
    if size_ratio < 0.7:
        score += 0.25
    elif size_ratio < 0.85:
        score += 0.12
    
    if y_diff > 0.08:
        score += 0.20
    elif y_diff > 0.04:
        score += 0.10
    
    if brightness_diff > 0.15:
        score += 0.18
    elif brightness_diff > 0.08:
        score += 0.08
    
    return min(score, 0.85)


def _analyze_face_edges(face_gray):
    edges = cv2.Canny(face_gray, 50, 150)
    
    edge_density = np.mean(edges > 0)
    
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    edge_continuity = np.sum(edges > 0) / (np.sum(dilated > 0) + 1e-8)
    
    sobelx = cv2.Sobel(face_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(face_gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(sobelx**2 + sobely**2)
    gradient_cv = np.std(gradient_mag) / (np.mean(gradient_mag) + 1e-8)
    
    score = 0.4
    
    if edge_density < 0.03:
        score += 0.22
    elif edge_density < 0.06:
        score += 0.10
    
    if edge_continuity < 0.4:
        score += 0.18
    elif edge_continuity < 0.6:
        score += 0.08
    
    if gradient_cv < 0.8:
        score += 0.15
    
    return min(score, 0.85)


def _analyze_proportions(face_gray, eye_cascade):
    h, w = face_gray.shape
    
    eyes = eye_cascade.detectMultiScale(face_gray, scaleFactor=1.1, minNeighbors=3, minSize=(10, 10))
    
    if len(eyes) < 2:
        return 0.50
    
    eyes = sorted(eyes, key=lambda e: e[1])[:2]
    eye_y = np.mean([e[1] + e[3]/2 for e in eyes])
    
    forehead_ratio = eye_y / h
    
    eye_centers = [(e[0] + e[2]/2, e[1] + e[3]/2) for e in eyes]
    inter_eye = abs(eye_centers[0][0] - eye_centers[1][0]) / w
    
    score = 0.35
    
    if forehead_ratio < 0.25 or forehead_ratio > 0.45:
        score += 0.20
    elif forehead_ratio < 0.30 or forehead_ratio > 0.40:
        score += 0.10
    
    if inter_eye < 0.25 or inter_eye > 0.50:
        score += 0.25
    elif inter_eye < 0.30 or inter_eye > 0.45:
        score += 0.12
    
    return min(score, 0.85)
