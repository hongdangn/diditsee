"""Procedural calibration movie with known presentation times and a brief light."""

from __future__ import annotations

import math
import random
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from .sampling import Event

FPS = 24
COUNT = 192
FLASH = Event(3.875, 4.125, "Beacon flashes")
QUESTION = "What color does the beacon above the cable car flash? If it stays dark, answer OFF."


def _landscape():
    # Draw at 2x for antialiasing and deterministic edges across platforms.
    y = np.arange(720)
    palette = np.array(
        [[54, 49, 118], [153, 100, 177], [255, 163, 133], [255, 221, 156], [76, 88, 150]]
    )
    sky = np.stack([np.interp(y, [0, 230, 400, 525, 719], c) for c in palette.T], axis=1)
    im = Image.fromarray(np.tile(sky.astype(np.uint8)[:, None, :], (1, 1280, 1)))
    d = ImageDraw.Draw(im)
    rng = random.Random(12)
    for _ in range(78):
        x = rng.randint(0, 1280)
        y = rng.randint(0, 250)
        r = rng.choice([1, 1, 2])
        d.ellipse((x - r, y - r, x + r, y + r), fill="#fff3d5")
    d.ellipse((858, 132, 1114, 388), fill="#ffe6ac")
    for x, y, w in [
        (80, 264, 237),
        (240, 248, 140),
        (920, 293, 339),
        (1040, 281, 120),
        (590, 324, 201),
    ]:
        d.rounded_rectangle((x, y, x + w, y + 5), 3, fill="#ffcaad")
    d.polygon(
        [
            (0, 463),
            (188, 341),
            (281, 404),
            (468, 293),
            (800, 478),
            (1098, 320),
            (1280, 475),
            (1280, 720),
            (0, 720),
        ],
        fill="#c47c9b",
    )
    d.polygon(
        [
            (0, 245),
            (126, 310),
            (294, 139),
            (368, 230),
            (402, 222),
            (584, 419),
            (740, 501),
            (914, 421),
            (1150, 226),
            (1280, 319),
            (1280, 720),
            (0, 720),
        ],
        fill="#77568f",
    )
    d.polygon(
        [(294, 139), (368, 230), (402, 222), (584, 419), (413, 348), (350, 314)], fill="#ac6e9b"
    )
    d.polygon(
        [
            (294, 139),
            (368, 230),
            (402, 222),
            (444, 269),
            (390, 243),
            (367, 266),
            (300, 209),
            (251, 239),
            (257, 209),
            (186, 248),
        ],
        fill="#ffcebb",
    )
    d.polygon(
        [(1150, 226), (1280, 319), (1280, 368), (1182, 302), (1172, 332), (1119, 309), (1050, 333)],
        fill="#ffc8b9",
    )
    d.polygon(
        [
            (0, 262),
            (252, 387),
            (319, 371),
            (720, 592),
            (938, 491),
            (1280, 361),
            (1280, 720),
            (0, 720),
        ],
        fill="#4b407c",
    )
    d.polygon(
        [
            (0, 493),
            (180, 442),
            (448, 498),
            (653, 626),
            (929, 516),
            (1280, 481),
            (1280, 720),
            (0, 720),
        ],
        fill="#37366b",
    )
    for _i in range(140):
        x = rng.randrange(1280)
        h = rng.randint(35, 165)
        y = int(716 - 260 * abs(x - 624) / 656)
        col = rng.choice(["#242752", "#242752", "#2b2b5d"])
        d.rectangle((x - 4, y, x + 4, 720), fill=col)
        for j in range(3):
            d.polygon(
                [
                    (x, y - h + j * h * 0.24),
                    (x - h * 0.19, y - h * 0.41 + j * h * 0.24),
                    (x + h * 0.19, y - h * 0.41 + j * h * 0.24),
                ],
                fill=col,
            )
    d.polygon([(0, 552), (645, 720), (1280, 550), (1280, 720), (0, 720)], fill="#191f46")
    return im


def render(bg, i):
    im = bg.copy()
    d = ImageDraw.Draw(im)
    x = round(116 + 1048 * i / (COUNT - 1))
    y = round(55 + x * 0.125)
    dark = "#171a3d"
    for off in [0, 15]:
        d.line((0, 55 + off, 1280, 215 + off), fill=dark, width=7)
    d.line((x - 24, y + 4, x + 24, y + 10), fill=dark, width=27)
    d.line((x, y, x, y + 115), fill=dark, width=11)
    d.rounded_rectangle((x - 117, y + 112, x + 117, y + 285), radius=41, fill=dark)
    d.rounded_rectangle((x - 110, y + 119, x + 110, y + 276), radius=34, fill="#ff952f")
    d.rounded_rectangle((x - 110, y + 213, x + 110, y + 276), radius=29, fill="#ee5b32")
    d.rectangle((x - 110, y + 218, x + 110, y + 245), fill="#ee5b32")
    for z in [-99, -31, 37]:
        d.rounded_rectangle((x + z, y + 138, x + z + 62, y + 218), 14, fill=dark)
        d.polygon(
            [
                (x + z + 6, y + 182),
                (x + z + 31, y + 145),
                (x + z + 52, y + 145),
                (x + z + 6, y + 204),
            ],
            fill="#363c6f",
        )
    d.line((x - 57, y + 248, x + 57, y + 248), fill="#ffbc69", width=5)
    d.rounded_rectangle((x - 77, y + 100, x + 77, y + 118), radius=8, fill=dark)
    active = FLASH.start <= i / FPS < FLASH.end
    d.ellipse((x - 29, y + 45, x + 29, y + 105), fill=dark)
    d.ellipse((x - 21, y + 53, x + 21, y + 96), fill="#54ff81" if active else "#494063")
    if active:
        for j in range(10):
            a = math.pi * j / 5
            d.line(
                [(x + math.cos(a) * r, y + 74 + math.sin(a) * r) for r in [36, 60]],
                fill="#6bff95",
                width=8,
            )
    return im.resize((640, 360), Image.Resampling.LANCZOS)


def make_demo(folder, force=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "summit.mp4"
    photo = folder / "beacon.png"
    if not force and (path.exists() or photo.exists()):
        raise FileExistsError("Demo media exists. Use a new folder or --force")
    bg = _landscape()
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)
        stream.codec_context.width, stream.codec_context.height = 640, 360
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.bit_rate = 2_000_000
        for i in range(COUNT):
            image = render(bg, i)
            if i == 96:
                image.save(photo)
            frame = av.VideoFrame.from_image(image)
            frame.pts = i
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path
