"""Presentation-order indexing and bounded thumbnail extraction for local media."""

from __future__ import annotations

import base64
import hashlib
import io
import math
import statistics
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

import av
from PIL import Image, ImageOps, UnidentifiedImageError

from .sampling import Event, nearest, uniform

MAX_FRAMES = 500_000
MAX_SLOTS = 768


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def thumb(im: Image.Image, edge=640) -> str:
    if max(im.size) > edge:
        im = ImageOps.contain(im, (edge, edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=86, subsampling=0)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _video(path):
    # A local file is required. Disable URL/network protocols in FFmpeg playlists.
    return av.open(str(path), options={"protocol_whitelist": "file"})


def _still(path):
    with Image.open(path) as im:
        if getattr(im, "is_animated", False):
            raise ValueError("Convert animated images to a video first")
        return ImageOps.exif_transpose(im).convert("RGB")


@dataclass
class Source:
    path: Path
    info: dict

    @property
    def times(self):
        return self.info["times"]

    @property
    def video(self):
        return self.info["kind"] == "video"

    @classmethod
    def load(cls, file):
        path = Path(file).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Local media file required: {path}")
        basic = dict(name=path.name, sha256=digest(path))
        try:
            im = _still(path)
        except UnidentifiedImageError:
            pass
        else:
            return cls(
                path,
                dict(
                    **basic,
                    kind="image",
                    times=[0.0],
                    width=im.width,
                    height=im.height,
                    duration=0.0,
                    fps=None,
                    timing="still",
                    vfr=False,
                ),
            )
        with _video(path) as container:
            if not container.streams.video:
                raise ValueError("No video stream found")
            stream = container.streams.video[0]
            rate = float(stream.average_rate or 0)
            pts = []
            w = h = 0
            tail = 0
            for frame in container.decode(video=0):
                if not pts:
                    w, h = frame.width, frame.height
                if (w, h) != (frame.width, frame.height):
                    raise ValueError("Video changes resolution midstream")
                pts.append(float(frame.time) if frame.time is not None else None)
                if len(pts) > MAX_FRAMES:
                    raise ValueError("Trim the video to 500,000 frames or fewer")
                tail = (
                    float((getattr(frame, "duration", 0) or 0) * frame.time_base)
                    if frame.time_base
                    else 0
                )
            if not pts:
                raise ValueError("No decodable frames")
            fallback = any(t is None or not math.isfinite(t) for t in pts)
            if fallback:
                if rate <= 0:
                    raise ValueError("Video has neither reliable PTS nor a frame rate")
                times = [i / rate for i in range(len(pts))]
            else:
                times = [round(t - pts[0], 9) for t in pts]
            steps = [b - a for a, b in zip(times, times[1:], strict=False)]
            if any(d < 0 for d in steps):
                raise ValueError("Non-monotonic video timestamps")
            typical = statistics.median(steps) if steps else 0
            if not rate:
                rate = 1 / (typical or tail or 1)
            duration = times[-1] + (tail if tail > 0 else typical or 1 / rate)
            return cls(
                path,
                dict(
                    **basic,
                    kind="video",
                    times=times,
                    width=w,
                    height=h,
                    duration=duration,
                    fps=rate,
                    timing="estimated" if fallback else "pts",
                    vfr=any(abs(d - typical) > max(0.0011, typical * 0.02) for d in steps),
                ),
            )

    def read(
        self,
        indices: set[int],
        events: list[Event],
        edge: int,
        preview_limit: int,
        max_edge=None,
        also_preview=(),
    ):
        def resized(im):
            if max_edge and max(im.size) > max_edge:
                return ImageOps.contain(im, (max_edge, max_edge), Image.Resampling.LANCZOS)
            return im

        if not self.video:
            im = _still(self.path)
            return {0: resized(im)}, {"0": thumb(im, edge)}
        n = len(self.times)
        preview = (
            (set(range(n)) if n <= preview_limit else set(uniform(self.times, preview_limit)))
            | indices
            | set(also_preview)
        )
        for e in events:
            a, b = bisect_left(self.times, e.start), bisect_left(self.times, e.end)
            if b > a:
                preview.add(min(b - 1, max(a, nearest(self.times, (e.start + e.end) / 2))))
        preview.update((0, n - 1))
        pictures = {}
        frames = {}
        with _video(self.path) as container:
            for j, frame in enumerate(container.decode(video=0)):
                if j not in preview:
                    continue
                im = frame.to_image()
                pictures[str(j)] = thumb(im, edge)
                if j in indices:
                    frames[j] = resized(im)
        if len(pictures) != len(preview) or digest(self.path) != self.info["sha256"]:
            raise ValueError("Source changed between decoding passes")
        return frames, pictures
