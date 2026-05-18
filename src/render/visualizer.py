"""
Stage 7 – Holographic Visualizer
Renders the combined HUD + 3D view in real-time.

Two windows:
  A. OpenCV HUD window – live webcam + overlays (skeleton, masks, depth, FPS)
  B. Open3D Visualizer – interactive 3D point cloud / mesh viewer

Key bindings:
  q / ESC  – quit
  e        – export current mesh as .obj/.glb
  d        – toggle depth map overlay
  s        – toggle skeleton overlay
  m        – toggle mask overlay
  p        – toggle point cloud visibility in 3D window
  h        – hide/show HUD
  c        – cycle colour mode (holographic / RGB / label)
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Optional, Dict, Any

log = logging.getLogger("HolographicVisualizer")

try:
    import open3d as o3d
    OPEN3D_OK = True
except ImportError:
    OPEN3D_OK = False
    log.warning("open3d not installed; 3D window disabled.")


# Iron-Man / holographic colour palette
HOLO_CYAN    = (0, 255, 220)      # BGR
HOLO_ORANGE  = (0, 140, 255)
HOLO_YELLOW  = (0, 230, 255)
HOLO_GREEN   = (50, 255, 140)
HUD_FONT     = cv2.FONT_HERSHEY_DUPLEX
HUD_SCALE    = 0.55
HUD_THICK    = 1


class HolographicVisualizer:
    """
    Manages both the OpenCV HUD overlay and the Open3D 3D viewer.

    Args:
        holo_mode:    apply cyan tint to frame (holographic look)
        show_skeleton: draw skeleton wire
        export_dir:   where exported models are saved
        export_format: 'glb', 'obj', or 'ply'
    """

    def __init__(
        self,
        holo_mode: bool = True,
        show_skeleton: bool = True,
        export_dir: Path = Path("output"),
        export_format: str = "glb",
    ):
        self.holo_mode = holo_mode
        self.show_skeleton = show_skeleton
        self.export_dir = Path(export_dir)
        self.export_format = export_format

        # Toggle states
        self._show_depth = False
        self._show_masks = True
        self._show_hud = True
        self._show_mesh = True
        self._colour_mode = 0   # 0=holo 1=rgb 2=label

        # 3D viewer
        self._vis3d = None
        self._geometry_map: Dict = {}
        self._vis3d_init = False

        if OPEN3D_OK:
            self._init_3d_viewer()

        cv2.namedWindow("AI 3D Scanner", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("AI 3D Scanner", 960, 540)

    def _init_3d_viewer(self):
        """Initialise Open3D visualizer window."""
        try:
            self._vis3d = o3d.visualization.Visualizer()
            self._vis3d.create_window(
                window_name="3D Reconstruction",
                width=640, height=480,
                left=980, top=0,
            )
            # Holographic render options
            opt = self._vis3d.get_render_option()
            opt.background_color = np.array([0.02, 0.02, 0.08])  # deep navy
            opt.point_size = 2.0
            opt.show_coordinate_frame = True
            opt.line_width = 2.0
            self._vis3d_init = True
            log.info("Open3D 3D viewer initialised.")
        except Exception as e:
            log.warning(f"3D viewer init failed: {e}")
            self._vis3d = None

    def render(self, result: Dict[str, Any], fps: float = 0.0) -> bool:
        """
        Render one frame. Called on the main thread.

        Args:
            result: dict from process loop containing frame, pose, seg, depth, etc.
            fps: current frames-per-second

        Returns:
            False if the user pressed quit, True to continue.
        """
        frame = result["frame"].copy()   # RGB uint8
        pose = result.get("pose")
        seg = result.get("seg")
        depth = result.get("depth")
        point_cloud = result.get("point_cloud")
        mesh = result.get("mesh")
        proc_ms = result.get("processing_ms", 0.0)

        # --- Holographic tint ---
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        if self.holo_mode:
            frame_bgr = self._apply_holo_tint(frame_bgr)

        # --- Mask overlay ---
        if self._show_masks and seg is not None and seg.masks:
            frame_bgr = self._draw_masks(frame_bgr, seg)

        # --- Skeleton overlay ---
        if self.show_skeleton and pose is not None and pose.detected:
            frame_bgr = self._draw_skeleton(frame_bgr, pose)

        # --- Depth overlay (quarter-screen) ---
        if self._show_depth and depth is not None:
            depth_vis = self._make_depth_overlay(depth, frame_bgr.shape)
            frame_bgr[0:depth_vis.shape[0], 0:depth_vis.shape[1]] = depth_vis

        # --- HUD text ---
        if self._show_hud:
            frame_bgr = self._draw_hud(frame_bgr, fps, proc_ms, pose, seg)

        # --- Scanline effect ---
        frame_bgr = self._scanlines(frame_bgr)

        cv2.imshow("AI 3D Scanner", frame_bgr)

        # --- Update 3D viewer ---
        if self._vis3d is not None and self._vis3d_init:
            self._update_3d_viewer(point_cloud, mesh)

        # --- Key handling ---
        key = cv2.waitKey(1) & 0xFF
        return self._handle_key(key, mesh)

    def _apply_holo_tint(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Apply a cyan holographic look: darken + boost blue/green channels."""
        frame = frame_bgr.astype(np.float32)
        frame *= 0.55  # darken
        frame[:, :, 0] = np.clip(frame[:, :, 0] * 1.4, 0, 255)  # boost B
        frame[:, :, 1] = np.clip(frame[:, :, 1] * 1.2, 0, 255)  # boost G
        frame[:, :, 2] *= 0.6                                      # reduce R
        return frame.astype(np.uint8)

    def _scanlines(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Subtle horizontal scanlines for sci-fi CRT effect."""
        h, w = frame_bgr.shape[:2]
        mask = np.ones((h, w, 1), dtype=np.float32)
        mask[::3] = 0.75   # every 3rd row slightly darker
        return (frame_bgr * mask).astype(np.uint8)

    def _draw_masks(self, frame_bgr: np.ndarray, seg) -> np.ndarray:
        """Draw semi-transparent holographic masks over segmented regions."""
        overlay = frame_bgr.copy()
        PART_COLOURS = {
            0: (0, 200, 255), 1: (180, 0, 255), 2: (0, 255, 120),
            3: (255, 120, 0), 4: (255, 40, 80), 5: (0, 120, 255),
            6: (120, 0, 255), 7: (200, 200, 0),
        }
        for mask, label in zip(seg.masks, seg.labels):
            colour = PART_COLOURS.get(label, (200, 200, 200))
            overlay[mask] = (
                overlay[mask] * 0.55 + np.array(colour) * 0.45
            ).astype(np.uint8)
            # Draw contour
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, colour, 1, cv2.LINE_AA)
        return overlay

    def _draw_skeleton(self, frame_bgr: np.ndarray, pose) -> np.ndarray:
        """Draw glowing skeleton joints and bones."""
        lms = pose.image_landmarks
        if lms is None:
            return frame_bgr

        # Draw bones
        for (i, j) in pose.skeleton_connections:
            if i >= len(lms) or j >= len(lms):
                continue
            if lms[i][2] < 0.3 or lms[j][2] < 0.3:
                continue
            p1 = (int(lms[i][0]), int(lms[i][1]))
            p2 = (int(lms[j][0]), int(lms[j][1]))
            # Glow: draw thick dim line + thin bright line
            cv2.line(frame_bgr, p1, p2, (0, 80, 60), 4, cv2.LINE_AA)
            cv2.line(frame_bgr, p1, p2, HOLO_CYAN, 1, cv2.LINE_AA)

        # Draw joints
        for lm in lms:
            if lm[2] < 0.3:
                continue
            pt = (int(lm[0]), int(lm[1]))
            cv2.circle(frame_bgr, pt, 5, (0, 40, 40), -1)
            cv2.circle(frame_bgr, pt, 3, HOLO_YELLOW, -1, cv2.LINE_AA)

        return frame_bgr

    def _make_depth_overlay(self, depth: np.ndarray, frame_shape) -> np.ndarray:
        """Generate a quarter-size depth map overlay (TURBO colourmap)."""
        h, w = frame_shape[:2]
        oh, ow = h // 3, w // 3
        depth_u8 = (depth * 255).astype(np.uint8)
        depth_col = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
        depth_col = cv2.resize(depth_col, (ow, oh))
        # Add border
        cv2.rectangle(depth_col, (0, 0), (ow - 1, oh - 1), HOLO_CYAN, 1)
        cv2.putText(depth_col, "DEPTH", (4, 14), HUD_FONT, 0.4, HOLO_CYAN, 1)
        return depth_col

    def _draw_hud(self, frame_bgr, fps, proc_ms, pose, seg) -> np.ndarray:
        """Draw Iron-Man style HUD overlay."""
        h, w = frame_bgr.shape[:2]

        # Corner brackets
        sz = 24
        for (x, y) in [(0, 0), (w - sz, 0), (0, h - sz), (w - sz, h - sz)]:
            cv2.line(frame_bgr, (x, y), (x + sz, y), HOLO_CYAN, 2)
            cv2.line(frame_bgr, (x, y), (x, y + sz), HOLO_CYAN, 2)

        # Centre cross-hair
        cx, cy = w // 2, h // 2
        cv2.line(frame_bgr, (cx - 20, cy), (cx + 20, cy), HOLO_CYAN, 1)
        cv2.line(frame_bgr, (cx, cy - 20), (cx, cy + 20), HOLO_CYAN, 1)
        cv2.circle(frame_bgr, (cx, cy), 30, HOLO_CYAN, 1)

        # Text info
        lines = [
            f"FPS: {fps:.1f}",
            f"PROC: {proc_ms:.1f}ms",
            f"POSE: {'LOCK' if (pose and pose.detected) else 'SCAN'}",
            f"PARTS: {len(seg.masks) if seg else 0}",
            f"MODE: {'HOLO' if self.holo_mode else 'RGB'}",
        ]
        for i, line in enumerate(lines):
            y_pos = 20 + i * 20
            cv2.putText(frame_bgr, line, (10, y_pos), HUD_FONT,
                        HUD_SCALE, HOLO_GREEN, HUD_THICK, cv2.LINE_AA)

        # Bottom status bar
        status = "[E]xport  [D]epth  [S]kel  [M]ask  [Q]uit"
        cv2.putText(frame_bgr, status, (10, h - 10), HUD_FONT,
                    0.45, HOLO_ORANGE, 1, cv2.LINE_AA)

        return frame_bgr

    def _update_3d_viewer(self, point_cloud, meshes):
        """Push updated geometry to the Open3D viewer."""
        if not OPEN3D_OK or self._vis3d is None:
            return

        try:
            # Clear old geometry
            for geom in self._geometry_map.values():
                self._vis3d.remove_geometry(geom, reset_bounding_box=False)
            self._geometry_map.clear()

            # Add point clouds
            if point_cloud is not None:
                for label, pcd in point_cloud.part_clouds.items():
                    self._vis3d.add_geometry(pcd, reset_bounding_box=(len(self._geometry_map) == 0))
                    self._geometry_map[f"pcd_{label}"] = pcd

            # Add meshes
            if self._show_mesh and meshes:
                for label, mesh in meshes.items():
                    mesh.compute_vertex_normals()
                    self._vis3d.add_geometry(mesh, reset_bounding_box=False)
                    self._geometry_map[f"mesh_{label}"] = mesh

            self._vis3d.poll_events()
            self._vis3d.update_renderer()
        except Exception as e:
            log.debug(f"3D viewer update error: {e}")

    def _handle_key(self, key: int, meshes) -> bool:
        """Process keyboard input. Returns False to quit."""
        if key in (ord('q'), 27):   # q or ESC
            return False
        elif key == ord('d'):
            self._show_depth = not self._show_depth
        elif key == ord('s'):
            self.show_skeleton = not self.show_skeleton
        elif key == ord('m'):
            self._show_masks = not self._show_masks
        elif key == ord('h'):
            self._show_hud = not self._show_hud
        elif key == ord('e') and meshes:
            self._export_meshes(meshes)
        return True

    def _export_meshes(self, meshes: Dict):
        """Export all meshes to files."""
        if not OPEN3D_OK:
            return
        export_dir = self.export_dir / "exports"
        export_dir.mkdir(exist_ok=True)
        for label, mesh in meshes.items():
            path = export_dir / f"part_{label}.{self.export_format}"
            o3d.io.write_triangle_mesh(str(path), mesh)
            log.info(f"Exported: {path}")

    def close(self):
        cv2.destroyAllWindows()
        if self._vis3d is not None:
            self._vis3d.destroy_window()
