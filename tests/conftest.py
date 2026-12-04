import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def make_image(tmp_path):
    def make(w, h, name="img.jpg"):
        rng = np.random.default_rng(0)
        p = tmp_path / name
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(p)
        return p
    return make


@pytest.fixture
def make_video(tmp_path):
    def make(w, h, n=12, name="clip.mp4"):
        import cv2
        p = tmp_path / name
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 24, (w, h))
        rng = np.random.default_rng(1)
        for _ in range(n):
            vw.write(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
        vw.release()
        return p
    return make
