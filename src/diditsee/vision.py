"""Recover individual RGB views from current still-image processors."""

from __future__ import annotations

import re

import numpy as np

from . import dense, qwen
from .media import thumb

IMAGE_ONLY = {"muse", "gemma4", "lfm3vl", "minicpm", "docling", "qwen4", "glm"}


def unpack(key, p, batch):
    """Return the expected placeholder count and views of one image, global first or last."""
    v = p.image_processor
    raw = batch["pixel_values"].detach().cpu().float().numpy()
    patch = getattr(v, "patch_size", None)
    if key == "docling":
        if raw.ndim != 5 or len(raw) != 1 or not batch["pixel_attention_mask"].all().item():
            raise ValueError("Expected a single, unpadded Docling example")
        return len(raw[0]) * p.image_seq_len, list(dense.recover_views(raw[0], v))
    if key == "minicpm":
        sizes = batch["target_sizes"].tolist()
        pieces = []
        offsets = 0
        expected = 0
        for h, w in sizes:
            end = offsets + h * w * patch
            tile = raw[0, :, :, offsets:end].reshape(3, patch, h, w, patch).transpose(0, 2, 1, 3, 4)
            tile = tile.reshape(1, 3, h * patch, w * patch)
            pieces.extend(dense.recover_views(tile, v))
            expected += h * w // p.image_token_divisor
            offsets = end
        if offsets != raw.shape[-1] or len(raw) != 1:
            raise ValueError("Inconsistent MiniCPM tile lengths")
        return expected, pieces
    if key == "gemma4":
        coords = batch["image_position_ids"].cpu().numpy()
        if len(coords) != 1 or len(raw) != 1:
            raise ValueError("Expected one Gemma image")
        valid = (coords[0] >= 0).all(axis=-1)
        xy = coords[0, valid]
        w, h = xy.max(axis=0) + 1
        if h * w != len(xy) or len(np.unique(xy, axis=0)) != len(xy):
            raise ValueError("Gemma patch positions do not cover a rectangle")
        grid = np.empty((h, w, patch, patch, 3), np.float32)
        grid[xy[:, 1], xy[:, 0]] = raw[0, valid].reshape(-1, patch, patch, 3)
        rgb = grid.transpose(4, 0, 2, 1, 3).reshape(1, 3, h * patch, w * patch)
        return len(xy) // v.pooling_kernel_size**2, list(dense.recover_views(rgb, v))
    (grid,) = batch["image_grid_thw"].tolist()
    t, h, w = grid
    if t != 1 or len(raw) != h * w:
        raise ValueError("Expected a single still image grid")
    n = h * w // v.merge_size**2
    if key == "muse":
        g = raw.reshape(h, w, v.temporal_patch_size, 3, patch, patch)[:, :, 0]
        rgb = g.transpose(2, 0, 3, 1, 4).reshape(1, 3, h * patch, w * patch)
        return n, list(dense.recover_views(rgb, v))
    return n, [next(qwen.recover(raw, grid, v))]


def still(key, p, batch, ids, edge):
    import torch

    n, views = unpack(key, p, batch)
    slot = p.image_token_id
    if n < 1 or ids.count(slot) != n:
        raise ValueError(f"Found {ids.count(slot)} visual placeholders, expected {n}")
    x = batch["pixel_values"].detach().cpu()
    global_index = len(views) - 1 if key == "docling" else 0
    out = dict(
        tokens=int(n),
        prompt_tokens=len(ids),
        tensor_shape=list(x.shape),
        dtype=str(x.dtype).removeprefix("torch."),
        processed_size=list(views[global_index].size),
        view_count=len(views),
        global_view=global_index,
        prompt_sha256=qwen._hash(np.asarray(ids, dtype="<i8")),
        tensor_sha256=qwen._hash(x.float().numpy()),
        auxiliary_sha256=dense._aux_digest(batch),
        bf16_sha256=qwen._hash(x.to(torch.bfloat16).view(torch.int16).numpy()),
    )
    if "image_grid_thw" in batch:
        out["grid"] = batch["image_grid_thw"][0].tolist()
    marker = p.tokenizer.decode([slot])
    text = p.tokenizer.decode(ids)

    out["prompt"] = re.sub(
        "(?:" + re.escape(marker) + ")+", lambda m: f"{marker}×{len(m[0]) // len(marker)}", text
    )
    return out, [thumb(v, edge) for v in views]
