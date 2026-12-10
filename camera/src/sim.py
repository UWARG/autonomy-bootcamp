"""SimCamera: YOUR Part 2 assignment.

A camera that makes up its own frames. Read ``src/fixed.py`` and its tests
first, then make ``tests/test_sim_camera.py`` pass:

    warg run camera test

``SimCamera(width=64, height=48)`` hands back a ``(height, width, 3)``
``uint8`` frame every time you ask, for as long as it's on, with ``index``
counting up from 0. Same rules as every camera
(``src/abstract_camera.py``), plus one:

A frame's pixels depend only on its index. Frame 2 always looks the same,
here or in any SimCamera built with the same size, and frames with different
indexes look different. Fill values, gradients, and
``numpy.random.default_rng(index)`` all work.
"""

import time

import numpy as np

from .abstract_camera import AbstractCamera
from .frame import CameraFrame


class SimCamera(AbstractCamera):
    """Fake camera that makes up its own frames.

    The docstring at the top of this file says what it has to do, and
    ``tests/test_sim_camera.py`` checks all of it.
    """

    def __init__(self, width: int = 64, height: int = 48) -> None:
        """Save the settings and set up whatever state you need.

        Args:
            width: Frame width in pixels.
            height: Frame height in pixels.
        """
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive integers")
        self.width = width
        self.height = height
        self._is_running = False
        self._frame_index = 0
        self._last_timestamp = 0.0

    def initialize_camera(self) -> bool:
        """Turn the fake camera on and start counting from index 0."""
        self._is_running = True
        self._frame_index = 0
        self._last_timestamp = time.monotonic()
        return True

    def capture_frame(self) -> CameraFrame:
        """Make up the next frame."""
        if not self._is_running:
            raise RuntimeError("Camera is not initialized or has been stopped")

        idx = self._frame_index
        # Deterministic pattern per frame index and shape (height, width, 3)
        y_grid, x_grid = np.mgrid[0 : self.height, 0 : self.width]
        r = ((x_grid * 7 + idx * 19) % 256).astype(np.uint8)
        g = ((y_grid * 11 + idx * 37) % 256).astype(np.uint8)
        b = (((x_grid + y_grid) * 5 + idx * 53) % 256).astype(np.uint8)
        rgb = np.stack((r, g, b), axis=-1).astype(np.uint8)

        now = time.monotonic()
        if now <= self._last_timestamp:
            # Guarantee strictly increasing timestamps even on fast clocks
            now = np.nextafter(self._last_timestamp, np.inf)
        self._last_timestamp = now

        self._frame_index += 1
        return CameraFrame(rgb=rgb.copy(), timestamp=float(now), index=idx)

    def stop(self) -> None:
        """Turn the fake camera off. Safe to call more than once."""
        self._is_running = False
