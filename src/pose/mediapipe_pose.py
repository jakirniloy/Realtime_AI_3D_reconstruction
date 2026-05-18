"""
Stage 2 – Pose Estimation
Uses MediaPipe Holistic to detect:
  - 33 body pose landmarks (3D world coordinates)
  - 21 × 2 hand landmarks (left + right)
  - 468 face mesh landmarks

Each landmark carries (x, y, z, visibility) where z is relative depth.

Mathematical note:
  MediaPipe outputs normalised image coords (x,y) in [0,1] and
  a world-space z in metres (hip-centre = origin). We convert:
    px = x * width    (pixel col)
    py = y * height   (pixel row)
    pz = z            (relative metres, needs scale-alignment with MiDaS)
"""

from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np
import mediapipe as mp
import cv2
import logging

log = logging.getLogger("PoseEstimator")

# MediaPipe body landmark indices for body-part grouping
PART_INDICES = {
    "head":        list(range(0, 11)),          # nose, eyes, ears, mouth
    "torso":       [11, 12, 23, 24],            # shoulders + hips
    "left_arm":    [11, 13, 15, 17, 19, 21],   # L shoulder → wrist → fingertip
    "right_arm":   [12, 14, 16, 18, 20, 22],
    "left_leg":    [23, 25, 27, 29, 31],
    "right_leg":   [24, 26, 28, 30, 32],
}

SKELETON_CONNECTIONS = [
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left arm
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    # Right arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    # Left leg
    (23, 25), (25, 27), (27, 29), (27, 31),
    # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32),
    # Head
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 9), (12, 10),
]


@dataclass
class PoseResult:
    """All landmark data from a single frame."""
    image_landmarks: Optional[np.ndarray] = None    # (N, 3) – pixel x,y + visibility
    world_landmarks: Optional[np.ndarray] = None    # (33, 4) – world x,y,z,visibility
    left_hand_landmarks: Optional[np.ndarray] = None  # (21, 3)
    right_hand_landmarks: Optional[np.ndarray] = None # (21, 3)
    face_landmarks: Optional[np.ndarray] = None     # (468, 3)
    skeleton_connections: List = field(default_factory=lambda: SKELETON_CONNECTIONS)
    part_indices: dict = field(default_factory=lambda: PART_INDICES)
    detected: bool = False


class PoseEstimator:
    """
    Wraps MediaPipe Holistic for simultaneous body + hand + face detection.

    Args:
        device: torch device string (unused by MediaPipe directly, kept for API consistency)
        min_detection_confidence: threshold for initial person detection
        min_tracking_confidence: threshold for subsequent frame tracking
        model_complexity: 0=lite, 1=full, 2=heavy
    """

    def __init__(
        self,
        device=None,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
    ):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            enable_segmentation=True,         # person segmentation mask
            smooth_segmentation=True,
            refine_face_landmarks=True,       # irises + detailed mouth
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        log.info(f"MediaPipe Holistic initialised (complexity={model_complexity})")

    def process(self, frame_rgb: np.ndarray) -> PoseResult:
        """
        Run holistic inference on an RGB frame.

        Returns a PoseResult with all detected landmarks.
        """
        h, w = frame_rgb.shape[:2]
        mp_result = self.holistic.process(frame_rgb)

        result = PoseResult()

        # Body pose (image + world coordinates)
        if mp_result.pose_landmarks:
            result.detected = True
            # Image landmarks → pixel coordinates
            lms = mp_result.pose_landmarks.landmark
            result.image_landmarks = np.array(
                [[lm.x * w, lm.y * h, lm.visibility] for lm in lms], dtype=np.float32
            )

            # World landmarks (metric, hip-centred)
            wlms = mp_result.pose_world_landmarks.landmark
            result.world_landmarks = np.array(
                [[lm.x, lm.y, lm.z, lm.visibility] for lm in wlms], dtype=np.float32
            )

        # Hands
        if mp_result.left_hand_landmarks:
            hlms = mp_result.left_hand_landmarks.landmark
            result.left_hand_landmarks = np.array(
                [[lm.x * w, lm.y * h, lm.z] for lm in hlms], dtype=np.float32
            )

        if mp_result.right_hand_landmarks:
            hlms = mp_result.right_hand_landmarks.landmark
            result.right_hand_landmarks = np.array(
                [[lm.x * w, lm.y * h, lm.z] for lm in hlms], dtype=np.float32
            )

        # Face mesh
        if mp_result.face_landmarks:
            flms = mp_result.face_landmarks.landmark
            result.face_landmarks = np.array(
                [[lm.x * w, lm.y * h, lm.z] for lm in flms], dtype=np.float32
            )

        return result

    def draw_skeleton(self, frame_bgr: np.ndarray, result: PoseResult, color=(0, 230, 180)) -> np.ndarray:
        """
        Draws the skeleton wire-frame onto a BGR frame.
        Used in the HUD overlay.
        """
        if result.image_landmarks is None:
            return frame_bgr

        lms = result.image_landmarks
        for (i, j) in SKELETON_CONNECTIONS:
            if i >= len(lms) or j >= len(lms):
                continue
            if lms[i][2] < 0.3 or lms[j][2] < 0.3:   # skip low-visibility joints
                continue
            pt1 = (int(lms[i][0]), int(lms[i][1]))
            pt2 = (int(lms[j][0]), int(lms[j][1]))
            cv2.line(frame_bgr, pt1, pt2, color, 2, cv2.LINE_AA)

        for lm in lms:
            pt = (int(lm[0]), int(lm[1]))
            cv2.circle(frame_bgr, pt, 4, (255, 255, 0), -1, cv2.LINE_AA)

        return frame_bgr

    def close(self):
        self.holistic.close()
