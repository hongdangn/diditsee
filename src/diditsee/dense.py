"""Inspect standard channels-first vision tensors without simulating a processor."""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np
from PIL import Image

from .media import thumb
from .qwen import _hash


def recover_views(pixels, proc):
    """Undo normalization per view. Preserve padding and tile order."""
    if pixels.ndim != 4 or pixels.shape[1] != 3:
        raise ValueError("Expected RGB views in channels-first order")
    mean = np.asarray(proc.image_mean, dtype=np.float32)
    std = np.asarray(proc.image_std, dtype=np.float32)
    for view in pixels:
        values = view.transpose(1, 2, 0)
        if proc.do_normalize:
            values = values * std + mean
        if proc.do_rescale:
            values = values / proc.rescale_factor
        yield Image.fromarray(np.rint(values).clip(0, 255).astype(np.uint8))


def _expected(family, p, batch, video, views, height, width):
    if family == "internvl":
        return p.image_seq_length * views
    if family == "smolvlm2":
        return p.image_seq_len * views
    if family == "florence":
        if views != 1:
            raise ValueError("Expected exactly one Florence image")
        return p.num_image_tokens
    if video:
        # The video tower pools the spatial lattice, followed by one newline.
        return views * math.ceil(math.sqrt(p.num_image_tokens) / 2) ** 2 + 1
    from transformers.models.llava_onevision.modeling_llava_onevision import (
        image_size_to_num_patches,
    )

    if batch["batch_num_images"].tolist() != [1] or tuple(batch["image_sizes"].shape) != (1, 2):
        raise ValueError("Supply one LLaVA-OneVision image")
    h, w = batch["image_sizes"][0].tolist()
    if image_size_to_num_patches([h, w], p.image_processor.image_grid_pinpoints, height) != views:
        raise ValueError("LLaVA image size and tile count disagree")
    n = p._get_number_of_features(h, w, height, width)
    return n - int(p.vision_feature_select_strategy == "default")


def _aux_digest(batch):
    """Fingerprint non-pixel visual metadata that can change a forward pass."""
    digest = hashlib.sha256()
    for name in (
        "pixel_attention_mask",
        "image_sizes",
        "batch_num_images",
        "image_position_ids",
        "target_sizes",
        "mm_token_type_ids",
    ):
        if name in batch:
            a = batch[name].detach().cpu().numpy()
            digest.update(f"{name}/{a.shape}/{a.dtype}".encode())
            digest.update(np.ascontiguousarray(a).view(np.uint8))
    return digest.hexdigest()


def _times(text, times, indices, family):
    # Only metadata attached to a visual block is a frame time.
    stamps = []
    if family == "smolvlm2":
        stamps = [
            60 * int(m) + int(s)
            for m, s in re.findall(r"Frame from (\d+):(\d\d):<fake_token_around_image>", text)
        ]
    groups = []
    for j, i in enumerate(indices):
        stamp = stamps[j] if j < len(stamps) else None
        groups.append(
            dict(
                indices=[i],
                pts=times[i],
                timestamp=stamp,
                error=abs(stamp - times[i]) if stamp is not None else None,
            )
        )
    complete = len(stamps) == len(indices)
    return dict(
        groups=groups,
        group_size=1,
        timestamp_count=len(stamps),
        max_error=max(row["error"] for row in groups) if complete else None,
        clock={
            "internvl": "frame ordinal",
            "llava": "no timestamp labels",
            "smolvlm2": "whole seconds (MM:SS)",
        }[family],
    )


def tensors(family, p, src, indices, ids, batch, edge):
    import torch

    video = src.video
    if video and family == "florence":
        raise ValueError("Florence-2 supports still images only")
    proc = p.video_processor if video else p.image_processor
    llava_video = video and family == "llava"
    key = "pixel_values_videos" if llava_video else "pixel_values"
    if key not in batch or ("pixel_values_videos" in batch and "pixel_values" in batch):
        raise ValueError("Expected one matching media item")
    pixels = batch[key].detach().cpu()
    array = pixels.float().numpy()
    views = array
    if family in ("smolvlm2", "llava"):
        if views.ndim != 5 or views.shape[0] != 1:
            raise ValueError("Supply one unpadded visual item")
        views = views[0]
    if views.ndim != 4 or views.shape[1] != 3 or not 1 <= len(views) <= 768:
        raise ValueError("Expected one sequence of channels-first RGB views")
    count, _, height, width = views.shape
    if video and count != len(indices):
        raise ValueError("The number of frame_indices must match the processed frame count")
    token = p.video_token_id if llava_video else p.image_token_id
    n = ids.count(token)
    expected = _expected(family, p, batch, video, count, height, width)
    if n != expected or n < 1:
        raise ValueError(f"Visual layout mismatch. Found {n} placeholders, expected {expected}")
    text = p.tokenizer.decode(ids, skip_special_tokens=False)
    marker = p.tokenizer.decode([token], skip_special_tokens=False)
    compact = re.sub(
        "(?:" + re.escape(marker) + ")+",
        lambda match: f"{marker}×{len(match[0]) // len(marker)}",
        text,
    )
    detail = dict(
        tokens=n,
        prompt_tokens=len(ids),
        prompt=compact,
        processed_size=[width, height],
        tensor_shape=list(array.shape),
        dtype=str(pixels.dtype).removeprefix("torch."),
        prompt_sha256=_hash(np.asarray(ids, dtype="<i8")),
        tensor_sha256=_hash(array),
        bf16_sha256=_hash(pixels.to(torch.bfloat16).view(torch.int16).numpy()),
        auxiliary_sha256=_aux_digest(batch),
    )
    if video:
        detail.update(_times(text, src.times, indices, family))
    else:
        # OneVision sends the global view first. InternVL and SmolVLM send it last.
        whole = 0 if family == "llava" else count - 1
        detail.update(view_count=count, global_view=whole)
    return detail, [thumb(im, edge) for im in recover_views(views, proc)]
