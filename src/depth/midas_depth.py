"""
Stage 4 – Monocular Depth Estimation (MiDaS)
Converts a single RGB image to a dense inverse-depth map and aligns it
to metric scale using pose landmark depth cues.

Mathematical foundations:
──────────────────────────
MiDaS outputs inverse depth d̃ = 1/Z (up to affine ambiguity):
  d̃_pred ≈ s * (1/Z_true) + t

Scale-alignment using pose skeleton anchors:
  Given N landmark pairs (d̃_i, Z_pose_i), solve in least-squares sense:
    [ d̃_1   1 ] [s]   [1/Z_pose_1]
    [ d̃_2   1 ] [t] = [1/Z_pose_2]
    ...
  → s, t = lstsq(A, b)
  → Z_metric = 1 / (s * d̃ + t)

Back-projection (pinhole camera model):
  X = (u - cx) * Z / fx
  Y = (v - cy) * Z / fy
  Z = depth_metric[v, u]
"""

import numpy as np
import cv2
import torch
import torch.nn.functional as F
import logging

log = logging.getLogger("DepthEstimator")


class DepthEstimator:
    """
    Args:
        model_type: 'DPT_Large' (best quality), 'DPT_Hybrid', 'MiDaS_small' (fastest)
        device: torch device
        half: FP16 inference
    """

    def __init__(
        self,
        model_type: str = "DPT_Large",
        device=None,
        half: bool = True,
    ):
        self.device = device or torch.device("cpu")
        self.half = half and str(self.device) == "cuda"
        self.model_type = model_type

        try:
            self.model = torch.hub.load(
                "intel-isl/MiDaS", model_type, verbose=False
            )
            self.model = self.model.to(self.device)
            self.model.eval()
            if self.half:
                self.model = self.model.half()

            midas_transforms = torch.hub.load(
                "intel-isl/MiDaS", "transforms", verbose=False
            )
            if model_type in ("DPT_Large", "DPT_Hybrid"):
                self.transform = midas_transforms.dpt_transform
            else:
                self.transform = midas_transforms.small_transform

            log.info(f"MiDaS {model_type} loaded on {self.device}")

        except Exception as e:
            log.error(f"MiDaS load failed: {e}. Using dummy depth (all zeros).")
            self.model = None
            self.transform = None

    @torch.no_grad()
    def process(self, frame_rgb: np.ndarray) -> np.ndarray:
        """
        Estimate depth from a single RGB frame.

        Returns:
            depth_map: (H, W) float32, normalised inverse depth [0, 1]
                       (larger value = closer to camera).
        """
        h, w = frame_rgb.shape[:2]

        if self.model is None:
            return np.zeros((h, w), dtype=np.float32)

        # Preprocess
        input_tensor = self.transform(frame_rgb).to(self.device)
        if self.half:
            input_tensor = input_tensor.half()

        # Inference
        prediction = self.model(input_tensor)

        # Resize back to frame size
        prediction = F.interpolate(
            prediction.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth = prediction.float().cpu().numpy()

        # Normalise to [0, 1] for display / downstream use
        d_min, d_max = depth.min(), depth.max()
        if d_max - d_min > 1e-6:
            depth = (depth - d_min) / (d_max - d_min)

        return depth.astype(np.float32)

    def align_to_metric(
        self,
        depth_norm: np.ndarray,
        pose_landmarks_world: np.ndarray,
        pose_landmarks_image: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
    ) -> np.ndarray:
        """
        Scale-align the normalised MiDaS depth to approximate metric depth
        using 3D world-space pose landmarks as ground-truth anchors.

        Args:
            depth_norm: (H, W) normalised inverse depth from MiDaS
            pose_landmarks_world: (33, 4) MediaPipe world landmarks (x,y,z,vis)
            pose_landmarks_image: (33, 3) pixel coords + visibility
            fx, fy, cx, cy: camera intrinsics

        Returns:
            depth_metric: (H, W) float32, approximate metric depth in metres
        """
        if pose_landmarks_world is None or pose_landmarks_image is None:
            # Fall back: rough scale from MiDaS max (assume 2m scene depth)
            depth_inv = depth_norm + 1e-6
            return (1.0 / depth_inv) * 2.0

        # Collect high-visibility anchor points
        anchors_d = []   # MiDaS inverse depth at anchor pixel
        anchors_z = []   # Pose world Z (negated: MediaPipe Z points toward camera)

        h, w = depth_norm.shape
        for i in range(33):
            vis = float(pose_landmarks_world[i, 3])
            if vis < 0.5:
                continue
            px = int(np.clip(pose_landmarks_image[i, 0], 0, w - 1))
            py = int(np.clip(pose_landmarks_image[i, 1], 0, h - 1))
            d_val = depth_norm[py, px]
            z_world = -float(pose_landmarks_world[i, 2]) + 1.5  # offset hip to ~1.5m

            if z_world > 0.1:  # sanity check
                anchors_d.append(d_val)
                anchors_z.append(1.0 / z_world)  # we're fitting in inverse space

        if len(anchors_d) < 4:
            return (1.0 / (depth_norm + 1e-6)) * 1.5  # rough fallback

        A = np.column_stack([np.array(anchors_d), np.ones(len(anchors_d))])
        b = np.array(anchors_z)
        result_lstsq = np.linalg.lstsq(A, b, rcond=None)
        s, t = result_lstsq[0]

        aligned_inv = np.clip(s * depth_norm + t, 1e-3, None)
        depth_metric = 1.0 / aligned_inv
        return depth_metric.astype(np.float32)

    def colorise(self, depth_norm: np.ndarray) -> np.ndarray:
        """Convert normalised depth to a BGR colour map for display."""
        depth_u8 = (depth_norm * 255).astype(np.uint8)
        return cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
