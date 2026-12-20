"""Locate local visual changes between two versions of the same frame.

This is reference-based pixel comparison, not a deepfake classifier or identity
recognizer. Registration follows OpenCV's feature matching/RANSAC approach.
"""

import cv2
import numpy as np


def split_versions(image_rgb, split=0.5, original_side="left"):
    if not 0 < split < 1 or original_side not in {"left", "right"}:
        raise ValueError("Choose a valid split and the side containing the original.")
    column = round(image_rgb.shape[1] * split)
    left, right = image_rgb[:, :column], image_rgb[:, column:]
    if min(left.shape[:2] + right.shape[:2]) < 64:
        raise ValueError("Each version must be at least 64 pixels wide and high.")
    return (left, right) if original_side == "left" else (right, left)


def _working_image(image):
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 64:
        raise ValueError("Use two readable RGB images at least 64 pixels wide and high.")
    scale = min(1.0, 1280 / max(image.shape[:2]))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()


def _faces_and_background(image, detector):
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    boxes = []
    if detector is None:
        return boxes, mask
    height, width = image.shape[:2]
    for face in detector.get(cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        if not np.isfinite(face.bbox).all() or face.det_score < 0.5:
            continue
        x1, y1, x2, y2 = map(int, face.bbox)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if min(x2 - x1, y2 - y1) < 16:
            continue
        boxes.append((x1, y1, x2, y2))
        mx, my = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
        cv2.rectangle(mask, (max(0, x1 - mx), max(0, y1 - my)),
                      (min(width, x2 + mx), min(height, y2 + my)), 0, -1)
    return sorted(boxes, key=lambda box: (box[2]-box[0])*(box[3]-box[1]), reverse=True), mask


def _register(reference, candidate, ref_background, candidate_background, already_aligned):
    if already_aligned or (reference.shape == candidate.shape and np.array_equal(reference, candidate)):
        if reference.shape != candidate.shape:
            raise ValueError("Images that already line up must have identical dimensions.")
        return np.eye(3), dict(method="supplied_framing", matches=0, inliers=0)
    orb = cv2.ORB_create(nfeatures=3000)
    first, desc1 = orb.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY), ref_background)
    second, desc2 = orb.detectAndCompute(cv2.cvtColor(candidate, cv2.COLOR_RGB2GRAY), candidate_background)
    if desc1 is None or desc2 is None or min(len(desc1), len(desc2)) < 20:
        raise ValueError("Not enough shared background detail to line up these images. Use two versions of the same frame with more context.")
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc2, desc1, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    if len(good) < 20:
        raise ValueError("These images cannot be lined up reliably. Use two versions of the same frame.")
    source = np.float32([second[match.queryIdx].pt for match in good])
    target = np.float32([first[match.trainIdx].pt for match in good])
    transform, inliers = cv2.findHomography(source, target, cv2.RANSAC, 3.0)
    if transform is None or inliers is None or not np.isfinite(transform).all():
        raise ValueError("Could not line up these images reliably.")
    accepted = inliers.reshape(-1).astype(bool)
    count = int(accepted.sum())
    area = cv2.contourArea(cv2.convexHull(target[accepted])) if count >= 3 else 0
    coverage = area / (reference.shape[0] * reference.shape[1])
    if count < 15 or count / len(good) < 0.5 or coverage < 0.08:
        raise ValueError("Shared details cover too little of the scene for a reliable comparison.")
    height, width = candidate.shape[:2]
    corners = np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]]).reshape(-1,1,2)
    projected = cv2.perspectiveTransform(corners, transform)
    area_ratio = cv2.contourArea(projected) / (reference.shape[0] * reference.shape[1])
    if not cv2.isContourConvex(projected) or not 0.2 <= area_ratio <= 5:
        raise ValueError("The images have incompatible framing for this comparison.")
    return transform, dict(method="background_features", matches=len(good), inliers=count,
                           scene_coverage=float(coverage))


def compare_versions(reference_rgb, candidate_rgb, detector=None, already_aligned=False):
    reference, candidate = _working_image(reference_rgb), _working_image(candidate_rgb)
    faces, ref_background = _faces_and_background(reference, detector)
    _, candidate_background = _faces_and_background(candidate, detector)
    transform, alignment = _register(reference, candidate, ref_background, candidate_background, already_aligned)
    height, width = reference.shape[:2]
    aligned = cv2.warpPerspective(candidate, transform, (width,height), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full(candidate.shape[:2],255,np.uint8),transform,(width,height),flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid,np.ones((7,7),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0) > 0
    if valid.mean() < 0.6:
        raise ValueError("The two versions overlap too little for a useful comparison.")
    background = valid & (ref_background > 0)
    limited_background = int(background.sum()) < 512
    if limited_background:
        background = valid
    # Estimate exposure/color offsets outside faces so a changed face cannot
    # explain away its own differences. Global recoloring is not the target.
    offset = np.clip(np.median((reference.astype(np.float32)-aligned)[background],axis=0),-20,20)
    corrected = np.clip(aligned.astype(np.float32)+offset,0,255)
    first = cv2.GaussianBlur(reference.astype(np.float32),(5,5),1)
    second = cv2.GaussianBlur(corrected,(5,5),1)
    difference = np.sqrt(np.mean((first-second)**2,axis=2))
    noise = difference[background]
    median = float(np.median(noise))
    deviation = float(np.median(np.abs(noise-median))) * 1.4826
    threshold = max(12.0,median+6*max(deviation,0.5))
    changed = ((difference>threshold) & valid).astype(np.uint8)*255
    changed = cv2.morphologyEx(changed,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    changed = cv2.morphologyEx(changed,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    changed = (changed>0) & valid
    regions = []
    for box in faces:
        x1,y1,x2,y2 = box
        local_valid = valid[y1:y2,x1:x2]
        fraction = float(changed[y1:y2,x1:x2][local_valid].mean()) if local_valid.any() else None
        comparable = float(local_valid.mean()) >= 0.9 and not limited_background
        regions.append(dict(box=list(box),changed_fraction=fraction,comparable=comparable,
                            differences_located=bool(comparable and fraction is not None and fraction>=0.05)))
    overlay = aligned.copy()
    overlay[changed] = (0.45*overlay[changed]+0.55*np.array([255,40,40])).astype(np.uint8)
    for region in regions:
        x1,y1,x2,y2 = region["box"]
        color = (255,80,40) if region["differences_located"] else (180,180,180)
        cv2.rectangle(overlay,(x1,y1),(x2,y2),color,2)
    return dict(reference=reference,aligned_candidate=aligned,overlay=overlay,change_mask=changed,
                changed_fraction=float(changed[valid].mean()),face_regions=regions,alignment=alignment,
                overlap=float(valid.mean()),difference_threshold=threshold,
                limited_background=limited_background,
                interpretation="Local visual changes relative to a supplied reference; not proof of a deepfake.")
