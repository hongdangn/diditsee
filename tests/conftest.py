from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image


def movie(path: Path, pts):
    with av.open(str(path), "w") as mux:
        stream = mux.add_stream("ffv1", rate=10)
        stream.codec_context.width = 128
        stream.codec_context.height = 64
        stream.codec_context.pix_fmt = "bgr0"
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, t in enumerate(pts):
            pixels = np.zeros((64, 128, 3), dtype=np.uint8)
            pixels[:] = [i * 11 % 256, (255 - 11 * i) % 256, i * 100 % 256]
            pixels[:, 64:, 2] = 255
            f = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            f.pts = t
            f.time_base = Fraction(1, 1000)
            for packet in stream.encode(f):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    return path


@pytest.fixture
def clip(tmp_path):
    return movie(tmp_path / "sample.mkv", range(0, 1200, 100))


@pytest.fixture
def vfr(tmp_path):
    return movie(tmp_path / "var.mkv", [500, 540, 660, 1580, 1600, 1650])


@pytest.fixture
def still(tmp_path):
    p = tmp_path / "still.png"
    im = Image.new("RGB", (352, 224), "red")
    im.putpixel((42, 50), (0, 255, 0))
    im.save(p)
    return p
