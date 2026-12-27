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
        self._shape = (height, width, 3)
        self._initialized = False
        self._index = 0
        self._last_timestamp = float("-inf")

    def initialize_camera(self) -> bool:
        self._index = 0
        self._initialized = True
        return True

    def capture_frame(self) -> CameraFrame:
        if not self._initialized:
            raise RuntimeError("Call initialize_camera() before capturing a frame")

        # Seeding per frame keeps images reproducible across camera restarts.
        rng = np.random.default_rng(self._index)
        rgb = rng.integers(0, 256, size=self._shape, dtype=np.uint8)
        timestamp = time.monotonic()
        if timestamp <= self._last_timestamp:
            timestamp = self._last_timestamp + 1e-6

        frame = CameraFrame(rgb=rgb, timestamp=timestamp, index=self._index)
        self._last_timestamp = timestamp
        self._index += 1
        return frame

    def stop(self) -> None:
        self._initialized = False
