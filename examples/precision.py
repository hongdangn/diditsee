"""Reproduce the Qwen RGB rounding check. Use the separate vLLM CPU environment."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from diditsee.catalog import MODELS
from diditsee.engine import Engine, prompt_for
from diditsee.media import Source


def measure(local=None):
    spec = MODELS["qwen"]
    engine = Engine(local or spec.repo, "vllm", spec.revision, local is not None)
    src = Source.load(Path(__file__).with_name("beacon.png"))
    frames, _ = src.read({0}, [], 640, 2, 384)
    image = frames[0]
    prompt = prompt_for(engine.p, "image", "What color is the cable car?")
    hf = engine.p(text=[prompt], images=[image], return_tensors="pt")
    ids, batch = engine._vllm(src, [0], image, prompt)
    ref = hf.pixel_values
    raw = batch["pixel_values"]
    if raw.dtype != torch.uint8 or ids != hf.input_ids[0].tolist() or raw.shape != ref.shape:
        raise ValueError("Expected vLLM's deferred-normalization path and aligned inputs")
    processor = engine.p.image_processor
    x = raw.float().reshape(len(raw), 3, -1)
    mean = torch.tensor(processor.image_mean).view(1, 3, 1)
    std = torch.tensor(processor.image_std).view(1, 3, 1)
    f = processor.rescale_factor
    for name, values in [
        ("rescale first", (x * f - mean) / std),
        ("fused", (x - mean * (1 / f)) / (std * (1 / f))),
    ]:
        a = values.reshape_as(ref)
        count = int((a.bfloat16() != ref.bfloat16()).sum())
        print(
            f"{name}  {count}/{a.numel()} BF16 differences, max FP32 error {float((a - ref).abs().max()):.8g}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Local Qwen3.5-0.8B processor directory")
    measure(parser.parse_args().checkpoint)
