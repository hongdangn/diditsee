"""Generate a short variable-frame-rate calibration clip, replay its source clock."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import av

from diditsee import inspect_video
from diditsee.demo import _landscape, render


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--out", type=Path, default=Path("clock-demo"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "variable.mkv"
    bg = _landscape()
    with av.open(str(path), "w") as mux:
        stream = mux.add_stream("ffv1", rate=10)
        codec = stream.codec_context
        codec.width, codec.height = 320, 180
        codec.pix_fmt = "bgr0"
        codec.time_base = Fraction(1, 1000)
        for t in [0, 40, 160, 1080, 1100, 1150]:
            im = render(bg, round(t * 191 / 1150)).resize((320, 180))
            frame = av.VideoFrame.from_image(im)
            frame.pts = t
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    report = inspect_video(
        path,
        frames=6,
        backend="transformers",
        model=args.model,
        offline=args.offline,
        replay="timestamps",
    )
    report.save(args.out / "clock.html")
    report.save(args.out / "clock.json")
    for r in report.runs:
        print(r["clock"], "maximum absolute error", round(r["max_error"] * 1000, 3), "ms")
    print("Same visual tensor", report.data["diff"]["tensor_sha256"])


if __name__ == "__main__":
    main()
