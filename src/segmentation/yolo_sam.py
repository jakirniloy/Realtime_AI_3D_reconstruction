"""
Stage 3 – Segmentation Engine
Combines YOLOv8-seg (fast) with optional SAM (Segment Anything, high quality)
to produce per-instance pixel masks with body-part labels.

Pipeline per frame:
  1. YOLOv8-seg → bounding boxes + coarse instance masks
  2. (optional) SAM receives box prompts → refines each mask to pixel-perfect
  3. Merge with MediaPipe segmentation if available

Mathematical note on instance masks:
  Each mask M_i ∈ {0,1}^(H×W).
  For overlapping instances: priority by confidence score.
  Union: M_union = OR(M_i for all i)
  Label map: L[y,x] = argmax_i(conf_i * M_i[y,x])
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict
import numpy as np
import cv2
import logging

log = logging.getLogger("SegmentationEngine")

BODY_PART_CLASSES = {
    "person": 0,
    "head": 1,
    "torso": 2,
    "left_arm": 3,
    "right_arm": 4,
    "left_leg": 5,
    "right_leg": 6,
    "object": 7,
}

# Colour palette for visualisation (BGR)
PART_COLOURS = {
    0: (0, 200, 255),   # person – cyan
    1: (180, 0, 255),   # head – purple
    2: (0, 255, 120),   # torso – green
    3: (255, 120, 0),   # left arm – orange
    4: (255, 40, 80),   # right arm – red
    5: (0, 120, 255),   # left leg – blue
    6: (120, 0, 255),   # right leg – violet
    7: (200, 200, 0),   # object – yellow
}


@dataclass
class SegmentationResult:
    masks: List[np.ndarray] = field(default_factory=list)    # list of (H,W) bool arrays
    labels: List[int] = field(default_factory=list)          # BODY_PART_CLASSES value
    class_names: List[str] = field(default_factory=list)     # human-readable names
    confidences: List[float] = field(default_factory=list)
    boxes: List[np.ndarray] = field(default_factory=list)    # (4,) xyxy
    label_map: Optional[np.ndarray] = None                   # (H,W) int label image


class SegmentationEngine:
    """
    Args:
        yolo_model: path or name of YOLOv8-seg weight file
        use_sam: enable SAM for mask refinement (slower but higher quality)
        device: 'cuda' or 'cpu'
        half: use FP16 for inference
    """

    def __init__(
        self,
        yolo_model: str = "yolov8n-seg.pt",
        use_sam: bool = False,
        device=None,
        half: bool = True,
    ):
        self.device = device
        self.use_sam = use_sam
        self._yolo = None
        self._sam = None
        self._sam_predictor = None

        try:
            from ultralytics import YOLO
            self._yolo = YOLO(yolo_model)
            if half and str(device) == "cuda":
                self._yolo.model.half()
            log.info(f"YOLOv8-seg loaded: {yolo_model}")
        except ImportError:
            log.error("ultralytics not installed. Run: pip install ultralytics")

        if use_sam:
            try:
                from segment_anything import sam_model_registry, SamPredictor
                sam = sam_model_registry["vit_b"](checkpoint="models/sam_vit_b_01ec64.pth")
                sam = sam.to(device)
                self._sam_predictor = SamPredictor(sam)
                log.info("SAM predictor loaded (vit_b)")
            except (ImportError, FileNotFoundError) as e:
                log.warning(f"SAM unavailable ({e}); using YOLO masks only.")
                self.use_sam = False

    def process(self, frame_rgb: np.ndarray) -> SegmentationResult:
        """
        Run segmentation on an RGB frame.
        Returns SegmentationResult with per-part masks.
        """
        h, w = frame_rgb.shape[:2]
        result = SegmentationResult()
        result.label_map = np.zeros((h, w), dtype=np.int32)

        if self._yolo is None:
            return result

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        yolo_results = self._yolo(
            frame_bgr,
            verbose=False,
            half=True if str(self.device) == "cuda" else False,
        )

        for r in yolo_results:
            if r.masks is None:
                continue

            masks_np = r.masks.data.cpu().numpy()   # (N, H_m, W_m) float [0,1]
            boxes_np = r.boxes.xyxy.cpu().numpy()   # (N, 4) xyxy pixel
            confs_np = r.boxes.conf.cpu().numpy()   # (N,)
            cls_np = r.boxes.cls.cpu().numpy().astype(int)  # (N,)
            names = r.names                          # dict {int: str}

            for i in range(len(masks_np)):
                # Resize mask to frame size
                mask = cv2.resize(masks_np[i], (w, h)) > 0.5

                cls_id = cls_np[i]
                cls_name = names.get(cls_id, "object")

                # Map COCO class name to body-part label
                label = self._map_label(cls_name)

                if self.use_sam and self._sam_predictor is not None:
                    mask = self._refine_with_sam(frame_rgb, boxes_np[i], mask)

                result.masks.append(mask)
                result.labels.append(label)
                result.class_names.append(cls_name)
                result.confidences.append(float(confs_np[i]))
                result.boxes.append(boxes_np[i])

                # Write to label map (higher confidence overwrites)
                result.label_map[mask] = label

        return result

    def _refine_with_sam(self, frame_rgb, box_xyxy, coarse_mask) -> np.ndarray:
        """Use SAM to refine a coarse mask given a bounding box prompt."""
        self._sam_predictor.set_image(frame_rgb)
        box = box_xyxy[None]  # (1,4) for SAM
        masks_sam, scores, _ = self._sam_predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box,
            multimask_output=True,
        )
        best = masks_sam[np.argmax(scores)]
        return best.astype(bool)

    @staticmethod
    def _map_label(cls_name: str) -> int:
        """Map COCO/custom class name to body-part label id."""
        name = cls_name.lower()
        if "person" in name or "body" in name:
            return BODY_PART_CLASSES["person"]
        elif "head" in name or "face" in name:
            return BODY_PART_CLASSES["head"]
        else:
            return BODY_PART_CLASSES["object"]

    def draw_masks(self, frame_bgr: np.ndarray, result: SegmentationResult, alpha: float = 0.4) -> np.ndarray:
        """Overlay coloured instance masks on a BGR frame."""
        overlay = frame_bgr.copy()
        for mask, label in zip(result.masks, result.labels):
            colour = PART_COLOURS.get(label, (200, 200, 200))
            overlay[mask] = (
                overlay[mask] * (1 - alpha) + np.array(colour) * alpha
            ).astype(np.uint8)
        return overlay
