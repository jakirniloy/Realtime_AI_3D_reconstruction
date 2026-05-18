"""
Stage 5 – Point Cloud Generation
Back-projects every depth pixel into 3D using the pinhole camera model,
then labels each 3D point with its segmentation class (body part / object).

Pinhole back-projection:
  X = (u - cx) * Z / fx      (u = pixel col, v = pixel row)
  Y = (v - cy) * Z / fy
  Z = depth_metric[v, u]

This gives a dense RGB-D point cloud. We then:
  1. Down-sample with voxel grid (speed + memory)
  2. Remove statistical outliers
  3. Attach per-point class labels
  4. Optionally augment sparse regions with pose skeleton keypoints

Output: list of Open3D PointCloud objects, one per detected part.
"""

import numpy as np
import logging
from typing import List, Optional, Dict
from dataclasses import dataclass

log = logging.getLogger("PointCloudGenerator")

try:
    import open3d as o3d
    OPEN3D_OK = True
except ImportError:
    log.warning("open3d not installed. Point cloud generation disabled.")
    OPEN3D_OK = False


@dataclass
class LabelledPointCloud:
    """A point cloud with per-point class labels."""
    points: np.ndarray      # (N, 3) float64 XYZ
    colors: np.ndarray      # (N, 3) float64 RGB in [0,1]
    labels: np.ndarray      # (N,) int32 body-part label
    part_clouds: Dict       # label_id → o3d.PointCloud


PART_COLORS_RGB = {
    0: (0.0, 0.78, 1.0),   # person – cyan
    1: (0.7, 0.0, 1.0),    # head – purple
    2: (0.0, 1.0, 0.47),   # torso – green
    3: (1.0, 0.47, 0.0),   # left arm – orange
    4: (1.0, 0.16, 0.31),  # right arm – red
    5: (0.0, 0.47, 1.0),   # left leg – blue
    6: (0.47, 0.0, 1.0),   # right leg – violet
    7: (0.78, 0.78, 0.0),  # object – yellow
}


class PointCloudGenerator:
    """
    Args:
        fx, fy: focal lengths in pixels
        cx, cy: principal point in pixels
        voxel_size: down-sampling grid size in metres (0 = no down-sampling)
        max_depth: clip depth beyond this value (metres)
        min_depth: clip depth below this value (metres)
    """

    def __init__(
        self,
        fx: float = 525.0,
        fy: float = 525.0,
        cx: float = 319.5,
        cy: float = 239.5,
        voxel_size: float = 0.01,
        max_depth: float = 5.0,
        min_depth: float = 0.2,
    ):
        self.fx, self.fy = fx, fy
        self.cx, self.cy = cx, cy
        self.voxel_size = voxel_size
        self.max_depth = max_depth
        self.min_depth = min_depth

        # Pre-build pixel grid (reused every frame)
        self._grid_built = False
        self._uu = self._vv = None

    def _ensure_grid(self, h: int, w: int):
        if self._grid_built and self._uu.shape == (h, w):
            return
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        self._uu = uu.astype(np.float32)
        self._vv = vv.astype(np.float32)
        self._grid_built = True

    def generate(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        masks: List[np.ndarray],
        labels: List[int],
        pose_landmarks: Optional[np.ndarray] = None,
    ) -> Optional[LabelledPointCloud]:
        """
        Generate a labelled point cloud from RGB + depth + masks.

        Args:
            rgb:   (H, W, 3) uint8 RGB
            depth: (H, W) float32 metric depth in metres
            masks: list of (H, W) bool masks per instance
            labels: list of int labels per instance
            pose_landmarks: (33, 4) world landmarks for skeleton augmentation

        Returns:
            LabelledPointCloud or None if no valid points
        """
        if not OPEN3D_OK:
            return None

        h, w = depth.shape
        self._ensure_grid(h, w)

        # --- Back-projection ---
        # X = (u - cx) * Z / fx
        # Y = (v - cy) * Z / fy
        Z = depth.astype(np.float64)
        X = (self._uu - self.cx) * Z / self.fx
        Y = (self._vv - self.cy) * Z / self.fy

        # Valid depth mask
        valid = (Z > self.min_depth) & (Z < self.max_depth)

        # Build label map (background = -1)
        label_map = np.full((h, w), -1, dtype=np.int32)
        for mask, lbl in zip(masks, labels):
            label_map[mask] = lbl

        # Extract valid pixels
        idx = np.where(valid)
        if len(idx[0]) == 0:
            return None

        pts = np.stack([X[idx], Y[idx], Z[idx]], axis=1)   # (N,3)
        cols = rgb[idx[0], idx[1]] / 255.0                  # (N,3) [0,1]
        lbls = label_map[idx[0], idx[1]]                    # (N,)

        # --- Per-part Open3D clouds ---
        part_clouds: Dict = {}
        unique_labels = np.unique(lbls[lbls >= 0])

        for lbl in unique_labels:
            mask_lbl = (lbls == lbl)
            if mask_lbl.sum() < 50:  # skip tiny clusters
                continue

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts[mask_lbl])

            part_col = np.array(PART_COLORS_RGB.get(int(lbl), (0.8, 0.8, 0.8)))
            part_col_arr = np.tile(part_col, (mask_lbl.sum(), 1))
            pcd.colors = o3d.utility.Vector3dVector(part_col_arr)

            # Down-sample
            if self.voxel_size > 0:
                pcd = pcd.voxel_down_sample(self.voxel_size)

            # Statistical outlier removal
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

            part_clouds[int(lbl)] = pcd

        # --- Augment with pose skeleton keypoints ---
        if pose_landmarks is not None:
            skel_pcd = self._skeleton_to_cloud(pose_landmarks)
            if skel_pcd is not None:
                part_clouds["skeleton"] = skel_pcd

        return LabelledPointCloud(
            points=pts,
            colors=cols,
            labels=lbls,
            part_clouds=part_clouds,
        )

    def _skeleton_to_cloud(self, landmarks_world: np.ndarray) -> Optional[object]:
        """Convert pose world landmarks to a small point cloud for augmentation."""
        if not OPEN3D_OK:
            return None
        visible = landmarks_world[:, 3] > 0.4
        kpts = landmarks_world[visible, :3].astype(np.float64)
        kpts[:, 1] *= -1   # flip Y to match right-hand coord system

        if len(kpts) < 3:
            return None

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(kpts)
        pcd.colors = o3d.utility.Vector3dVector(
            np.tile([1.0, 1.0, 0.0], (len(kpts), 1))  # yellow joints
        )
        return pcd
