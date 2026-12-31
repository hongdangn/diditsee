"""Adapters at the processor boundary. The sampled array is the experiment input."""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np
from PIL import Image

from .media import thumb


def _hash(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def recover(pixels, grid, proc):
    """Reverse the Qwen (merge-major) patch packing and normalization for display."""
    t, h, w = grid
    p, m, k = proc.patch_size, proc.merge_size, proc.temporal_patch_size
    blocks = pixels.reshape(t, h // m, w // m, m, m, 3, k, p, p)
    arr = blocks.transpose(0, 6, 1, 3, 7, 2, 4, 8, 5).reshape(t * k, h * p, w * p, 3)
    mean = np.asarray(proc.image_mean, dtype=np.float32)
    std = np.asarray(proc.image_std, dtype=np.float32)
    for frame in arr:
        values = (frame * std + mean) / proc.rescale_factor
        yield Image.fromarray(np.clip(np.rint(values), 0, 255).astype(np.uint8))


def metadata(src, indices=None):
    from transformers.video_utils import VideoMetadata

    return VideoMetadata(
        total_num_frames=len(src.times),
        duration=src.info["duration"],
        fps=src.info["fps"],
        frames_indices=list(indices) if indices is not None else None,
    )


def format_prompt(processor, kind, question):
    if "<|" in question:
        raise ValueError("Avoid special token delimiters in questions")
    messages = [{"role": "user", "content": [{"type": kind}, {"type": "text", "text": question}]}]
    kwargs = (
        {"enable_thinking": False} if "enable_thinking" in (processor.chat_template or "") else {}
    )
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **kwargs
    )


def _summary(ids, processor, src, indices, grid, arr, proc, edge):
    video = src.video
    k = proc.temporal_patch_size
    slot = processor.video_token_id if video else processor.image_token_id
    groups = grid[0]
    expected = math.prod(grid) // proc.merge_size**2
    num = ids.count(slot)
    if num != expected:
        raise ValueError(
            f"Unsupported visual layout: {num} placeholder IDs for {expected} features"
        )
    text = processor.tokenizer.decode(ids, skip_special_tokens=False)
    compact = re.sub(
        r"(<\|(?:video|image)_pad\|>)(?:\1)*", lambda x: f"{x[1]}×{x[0].count(x[1])}", text
    )
    padded = groups * k - len(indices) if video else 0
    if video and not 0 <= padded < k:
        raise ValueError("The backend altered the supplied frame count")
    stamps = [float(s) for s in re.findall(r"<([0-9.]+) seconds>\s*<\|vision_start\|>", text)]
    times = src.times
    slots = indices + [indices[-1]] * padded
    temporal = []
    if video:
        for j in range(groups):
            chunk = slots[j * k : (j + 1) * k]
            ref = (times[chunk[0]] + times[chunk[-1]]) / 2
            stamp = stamps[j] if j < len(stamps) else None
            temporal.append(
                dict(
                    indices=chunk,
                    pts=ref,
                    timestamp=stamp,
                    error=None if stamp is None else abs(stamp - ref),
                )
            )
    complete = video and len(stamps) == groups
    detail = dict(
        tokens=num,
        grid=grid,
        group_size=k if video else 1,
        padding=padded,
        processed_size=[grid[2] * proc.patch_size, grid[1] * proc.patch_size],
        tensor_sha256=_hash(arr),
        tensor_shape=list(arr.shape),
        dtype=str(arr.dtype),
        prompt_sha256=_hash(np.asarray(ids, dtype="<i8")),
        prompt_tokens=len(ids),
        prompt=compact,
        groups=temporal,
        timestamp_count=len(stamps),
        max_error=max(x["error"] for x in temporal) if complete else None,
    )
    pictures = [
        thumb(im, edge) for i, im in enumerate(recover(arr, grid, proc)) if i < len(indices)
    ]
    return detail, pictures


def _tensors(p, src, indices, ids, batch, edge):
    import torch

    kind = src.info["kind"]
    proc = p.video_processor if src.video else p.image_processor
    grid = [int(x) for x in batch[kind + "_grid_thw"].reshape(-1).tolist()]
    if len(grid) != 3 or (not src.video and grid[0] != 1):
        raise ValueError("Provide exactly one visual item")
    pixels = batch["pixel_values_videos" if src.video else "pixel_values"].detach().cpu()
    arr = pixels.float().numpy()
    normalized = pixels
    if pixels.dtype == torch.uint8:
        # vLLM 0.36 may defer channel normalization until device execution.
        # Qwen patch layout is [grid, channel, temporal, y, x].
        x = pixels.float().reshape(len(pixels), 3, -1)
        mean = torch.as_tensor(proc.image_mean).view(1, 3, 1)
        std = torch.as_tensor(proc.image_std).view(1, 3, 1)
        # Match Transformers' fused normalization. Multiplying x by the
        # reciprocal first shifts a BF16 boundary at RGB value 127.
        scale = 1.0 / proc.rescale_factor
        normalized = ((x - mean * scale) / (std * scale)).reshape_as(pixels)
    detail, pics = _summary(ids, p, src, indices, grid, normalized.float().numpy(), proc, edge)
    detail["tensor_sha256"] = _hash(arr)
    detail["normalized_bf16_sha256"] = _hash(
        normalized.to(torch.bfloat16).view(torch.int16).numpy()
    )
    if pixels.dtype == torch.uint8:
        detail["adjustment"] = (
            "Uint8 processor output. Display and normalized comparison use the processor's RGB rescale, mean and standard deviation. Raw fingerprints are preserved."
        )
    detail["dtype"] = str(pixels.dtype).removeprefix("torch.")
    detail["bf16_sha256"] = _hash(pixels.to(torch.bfloat16).view(torch.int16).numpy())
    return detail, pics
