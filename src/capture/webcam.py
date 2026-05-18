"""
Stage 1 – Webcam Capture
Threaded capture that decouples camera I/O from processing.
"""

import cv2
import threading
import queue
import logging
import time

log = logging.getLogger("WebcamCapture")


class WebcamCapture:
    """
    Spawns a daemon thread that continuously reads frames from the webcam
    and pushes them into output_queue. Drops frames when the queue is full
    (backpressure) to always expose the freshest frame.
    """

    def __init__(
        self,
        camera_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        output_queue: queue.Queue = None,
    ):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.output_queue = output_queue or queue.Queue(maxsize=4)

        self._cap: cv2.VideoCapture = None
        self._thread: threading.Thread = None
        self._running = False

    def start(self):
        self._cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW if cv2.os.name == "nt" else 0)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        # Minimize internal buffering for lower latency
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.camera_id}")

        # Actual reported resolution (may differ from requested)
        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info(f"Camera {self.camera_id} opened: {actual_w}×{actual_h} @ {self.fps}fps")

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                log.warning("Frame read failed; retrying...")
                time.sleep(0.01)
                continue

            # BGR (OpenCV default) → RGB for all downstream models
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Non-blocking put: drop oldest frame if queue is full
            if self.output_queue.full():
                try:
                    self.output_queue.get_nowait()
                except queue.Empty:
                    pass
            self.output_queue.put(frame_rgb)

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
        log.info("Camera released.")
