"""Pure image geometry for face/eye crops, independent of MediaPipe imports"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

# Established FaceMesh landmark indices (valid with MediaPipe FaceLandmarker).
EYE_A = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
EYE_B = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)


@dataclass(frozen=True)
class EyeRegion:
    label: str             # Screen-left / Screen-right after optional mirror
    bounds: Tuple[int, int, int, int]   # x1, y1, x2, y2; end-exclusive
    image: np.ndarray
    contour: np.ndarray     # Nx2 int32 pixel coordinates


def _pixels(landmarks, indices, frame_width: int, frame_height: int) -> Optional[np.ndarray]:
    """Get pixel coordinates; return None for invalid/incomplete landmark sets."""
    if not landmarks or max(indices) >= len(landmarks):
        return None
    vals = []
    for idx in indices:
        landmark = landmarks[idx]
        x, y = float(landmark.x), float(landmark.y)
        if not np.isfinite(x) or not np.isfinite(y):
            return None
        vals.append([round(x * (frame_width - 1)), round(y * (frame_height - 1))])
    return np.asarray(vals, dtype=np.int32)


def extract_eye_regions(frame: np.ndarray, landmarks, horizontal_padding: float = 0.30,
                        vertical_padding: float = 0.75,
                        minimum_eye_width: int = 9) -> Dict[str, EyeRegion]:
    """Extract two independent eye crops, clamped to the current frame.

    The screen-relative names avoid left/right anatomical ambiguity on mirrored webcams.
    Crop sizes are based on eyelid contour width; closed eyes remain crop-able.
    """
    if frame is None or frame.ndim != 3 or frame.shape[0] < 2 or frame.shape[1] < 2:
        return {}
    h, w = frame.shape[:2]
    candidates = []
    for indices in (EYE_A, EYE_B):
        contour = _pixels(landmarks, indices, w, h)
        if contour is None:
            return {}
        left = int(contour[:, 0].min())
        right = int(contour[:, 0].max())
        top = int(contour[:, 1].min())
        bottom = int(contour[:, 1].max())
        width = right - left
        if width < minimum_eye_width:
            return {}
        # Vertical padding is proportional to *width*, not lid opening height.
        # This keeps eye crops usable even when eyelids are shut.
        cx = (left + right) / 2
        cy = (top + bottom) / 2
        half_w = width * (0.5 + horizontal_padding)
        half_h = max(width * vertical_padding / 2, (bottom - top) / 2 + 3)
        x1 = max(0, int(np.floor(cx - half_w)))
        y1 = max(0, int(np.floor(cy - half_h)))
        x2 = min(w, int(np.ceil(cx + half_w)) + 1)
        y2 = min(h, int(np.ceil(cy + half_h)) + 1)
        if x2 - x1 < minimum_eye_width or y2 - y1 < 4:
            return {}
        candidates.append(((left + right) / 2, (x1, y1, x2, y2), contour))

    candidates.sort(key=lambda t: t[0])
    out = {}
    for label, (_, bounds, contour) in zip(("Screen-left", "Screen-right"), candidates):
        x1, y1, x2, y2 = bounds
        out[label] = EyeRegion(label, bounds, frame[y1:y2, x1:x2].copy(), contour)
    return out




# Outer eye corners and two pairs of corresponding upper/lower eyelid landmarks.
# Geometric EAR is a heuristic: it is NOT the ResNet18 classification output.
EAR_LANDMARKS = (
    (33, 133, (160, 144), (158, 153)),
    (362, 263, (385, 380), (387, 373)),
)

def eye_aspect_ratios(landmarks, frame_width: int, frame_height: int) -> Dict[str, float]:
    """Return left/right ON-SCREEN eye aspect ratios (EAR).

    EAR = (vertical_distance_1 + vertical_distance_2) / (2 * eye_corner_width).
    It decreases as eyelids close, but a fixed threshold is not universal.
    Missing/invalid points are omitted rather than interpreted as Open.
    """
    if frame_width < 2 or frame_height < 2:
        return {}
    candidates = []
    for corner1, corner2, pair1, pair2 in EAR_LANDMARKS:
        indices = (corner1, corner2, *pair1, *pair2)
        points = _pixels(landmarks, indices, frame_width, frame_height)
        if points is None:
            return {}
        points = points.astype(float)
        width = float(np.linalg.norm(points[0] - points[1]))
        if width < 9:
            return {}
        v1 = float(np.linalg.norm(points[2] - points[3]))
        v2 = float(np.linalg.norm(points[4] - points[5]))
        ear = (v1 + v2) / (2.0 * width)
        if not np.isfinite(ear) or not (0 <= ear <= 0.8):
            return {}
        center_x = float((points[0, 0] + points[1, 0]) / 2.0)
        candidates.append((center_x, ear))
    candidates.sort(key=lambda sample: sample[0])
    return {label: round(ear, 3) for label, (_, ear) in zip(('Screen-left', 'Screen-right'), candidates)}
