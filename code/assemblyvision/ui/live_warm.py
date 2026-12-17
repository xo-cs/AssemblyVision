"""The live pose model on one long lived thread (2026-12-17, demo).

The first prediction in a new thread takes about 2 s (an Ultralytics or PyTorch set up per thread), and every live session
runs its frames in a new thread, so every Start waited about 2 s for its first overlay. OneThreadPose runs the model's
load, warm up and every prediction on one thread that lives as long as the app; a session hands its frame over and
waits for the result (well under a millisecond extra). Used by GradioApp.warm_live; the live code itself is unchanged.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np


class OneThreadPose:
    def __init__(self, factory, shapes=((480, 640), (360, 640), (720, 1280))):
        self._ex = ThreadPoolExecutor(1, thread_name_prefix="live-pose")
        self.inner = self._ex.submit(factory).result()
        for h, w in shapes:                        # 4:3 and 16:9 frames, on the same thread as later predictions
            self.predict(np.zeros((h, w, 3), np.uint8))

    def predict(self, rgb: np.ndarray):
        return self._ex.submit(self.inner.predict, rgb).result()

    def release(self) -> None:
        if hasattr(self.inner, "release"):
            self._ex.submit(self.inner.release).result()
        self._ex.shutdown(wait=False)
