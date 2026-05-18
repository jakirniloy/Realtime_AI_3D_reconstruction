"""
Real-Time AI 3D Reconstruction Pipeline
========================================
Main orchestrator that connects all 7 stages:
  Webcam → Pose → Segmentation → Depth → PointCloud → Mesh → Render

Author: Generated for research / educational use
Requires: see requirements.txt
"""

import cv2
import numpy as np
import threading
import queue
import time
import logging
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

from capture.webcam import WebcamCapture
from pose.mediapipe_pose import PoseEstimator
from segmentation.yolo_sam import SegmentationEngine
from depth.midas_depth import DepthEstimator
from pointcloud.generator import PointCloudGenerator
from mesh.reconstructor import MeshReconstructor
from render.visualizer import HolographicVisualizer
from utils.fps_counter import FPSCounter
from utils.gpu_utils import get_device, print_gpu_info

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("Pipeline")


@dataclass
class PipelineConfig:
    # Camera
    camera_id: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30

    # Camera intrinsics (calibrate for your webcam; these are reasonable defaults)
    fx: float = 525.0
    fy: float = 525.0
    cx: float = 319.5
    cy: float = 239.5

    # Models
    yolo_model: str = "yolov8n-seg.pt"       # nano for speed; use yolov8x-seg for quality
    midas_model: str = "DPT_Large"            # or "MiDaS_small" for speed
    use_sam: bool = False                      # SAM is slow; enable for best quality

    # Processing
    use_gpu: bool = True
    half_precision: bool = True               # FP16 speeds up inference ~2x
    queue_size: int = 4                       # frame buffer depth

    # Output
    output_dir: Path = Path("output")
    export_format: str = "glb"               # "obj", "glb", or "ply"
    auto_export_interval: int = 0            # frames; 0 = manual only (press 'e')

    # Rendering style
    holo_mode: bool = True                   # cyan holographic tint
    show_skeleton: bool = True
    show_point_cloud: bool = True
    show_mesh: bool = True
    show_depth: bool = False                 # depth map overlay (press 'd' to toggle)


class RealtimePipeline:
    """
    Connects all processing stages in a multi-threaded producer-consumer chain.

    Thread layout:
      [capture_thread] → frame_q → [process_thread] → result_q → [render_thread]

    The render thread runs on the main thread (required by most GUI backends).
    """

    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self.device = get_device(config.use_gpu)
        print_gpu_info(self.device)

        log.info("Initializing pipeline stages...")

        # Queues
        self.frame_q: queue.Queue = queue.Queue(maxsize=config.queue_size)
        self.result_q: queue.Queue = queue.Queue(maxsize=2)

        # Stage 1 – Capture
        self.capture = WebcamCapture(
            camera_id=config.camera_id,
            width=config.frame_width,
            height=config.frame_height,
            fps=config.target_fps,
            output_queue=self.frame_q,
        )

        # Stage 2 – Pose estimation
        self.pose = PoseEstimator(device=self.device)

        # Stage 3 – Segmentation
        self.seg = SegmentationEngine(
            yolo_model=config.yolo_model,
            use_sam=config.use_sam,
            device=self.device,
            half=config.half_precision,
        )

        # Stage 4 – Depth estimation
        self.depth_est = DepthEstimator(
            model_type=config.midas_model,
            device=self.device,
            half=config.half_precision,
        )

        # Stage 5 – Point cloud
        self.pc_gen = PointCloudGenerator(
            fx=config.fx, fy=config.fy,
            cx=config.cx, cy=config.cy,
        )

        # Stage 6 – Mesh reconstruction
        self.mesh_rec = MeshReconstructor(output_dir=config.output_dir)

        # Stage 7 – Interactive rendering
        self.renderer = HolographicVisualizer(
            holo_mode=config.holo_mode,
            show_skeleton=config.show_skeleton,
            export_dir=config.output_dir,
            export_format=config.export_format,
        )

        self.fps = FPSCounter(window=30)
        self._running = False
        self._frame_count = 0

    def _process_loop(self):
        """Runs in a background thread: pulls frames, runs all stages 2-6."""
        log.info("Process thread started.")
        while self._running:
            try:
                frame = self.frame_q.get(timeout=1.0)
            except queue.Empty:
                continue

            t0 = time.perf_counter()

            # -- Stage 2: Pose estimation --
            pose_result = self.pose.process(frame)

            # -- Stage 3: Segmentation --
            seg_result = self.seg.process(frame)

            # -- Stage 4: Depth estimation --
            depth_map = self.depth_est.process(frame)

            # -- Stage 5: Point cloud generation --
            point_cloud = self.pc_gen.generate(
                rgb=frame,
                depth=depth_map,
                masks=seg_result.masks,
                labels=seg_result.labels,
                pose_landmarks=pose_result.world_landmarks,
            )

            # -- Stage 6: Mesh reconstruction (every N frames to keep real-time) --
            mesh = None
            if self._frame_count % 15 == 0 and point_cloud is not None:
                mesh = self.mesh_rec.reconstruct(point_cloud)

            processing_ms = (time.perf_counter() - t0) * 1000

            result = {
                "frame": frame,
                "pose": pose_result,
                "seg": seg_result,
                "depth": depth_map,
                "point_cloud": point_cloud,
                "mesh": mesh,
                "processing_ms": processing_ms,
            }

            # Drop old results if render is falling behind
            if not self.result_q.full():
                self.result_q.put(result)

            self._frame_count += 1

        log.info("Process thread stopped.")

    def run(self):
        """Start the pipeline. Rendering runs on main thread."""
        self._running = True
        self.capture.start()

        process_thread = threading.Thread(target=self._process_loop, daemon=True)
        process_thread.start()

        log.info("Pipeline running. Keys: [e]=export  [d]=depth  [s]=skeleton  [q]=quit")

        try:
            while self._running:
                try:
                    result = self.result_q.get(timeout=1.0)
                except queue.Empty:
                    continue

                fps = self.fps.tick()
                keep_running = self.renderer.render(result, fps=fps)

                if not keep_running:
                    break

                # Auto-export
                if (self.cfg.auto_export_interval > 0
                        and self._frame_count % self.cfg.auto_export_interval == 0
                        and result.get("mesh") is not None):
                    self.mesh_rec.export(result["mesh"], frame_id=self._frame_count)

        except KeyboardInterrupt:
            log.info("Interrupted by user.")
        finally:
            self.stop()

    def stop(self):
        log.info("Shutting down pipeline...")
        self._running = False
        self.capture.stop()
        self.renderer.close()


def main():
    config = PipelineConfig()
    pipeline = RealtimePipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
