"""Local-only integration tests. No automatic model downloads."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from diditsee import compare, inspect_image, inspect_video
from diditsee.qwen import recover


def local(var):
    value = os.getenv(var)
    if not value:
        pytest.skip("Set " + var + " to a local model directory")
    assert Path(value).is_dir()
    return value


@pytest.fixture(params=["DIDITSEE_QWEN35", "DIDITSEE_QWEN3VL"])
def model(request):
    return local(request.param)


@pytest.mark.hf
def test_native_image_and_video(model, clip, still):
    args = dict(backend="transformers", model=model, offline=True)
    img = inspect_image(still, **args)
    assert img.runs[0]["processed_size"] == [352, 224]
    assert img.runs[0]["tokens"] == 77
    a = inspect_video(clip, frames=5, **args).runs[0]
    assert a["indices"] == [0, 3, 6, 8, 11]
    assert a["grid"] == [3, 4, 8] and a["tokens"] == 24 and a["padding"] == 1
    assert a["groups"][-1]["indices"] == [11, 11]
    assert a["max_error"] <= 0.05 + 1e-8
    assert a["prompt"].count("<|video_pad|>×8") == 3
    assert a["prompt_tokens"] > a["tokens"]


@pytest.mark.hf
def test_timestamps_replay(model, vfr):
    a = inspect_video(
        vfr, backend="transformers", frames=6, replay="timestamps", model=model, offline=True
    )
    left, right = a.runs
    assert left["max_error"] > 0.1
    assert right["max_error"] <= 0.050001
    assert left["tensor_sha256"] == right["tensor_sha256"]
    assert left["prompt_sha256"] != right["prompt_sha256"]
    assert left["indices"] == right["indices"]


@pytest.mark.hf
def test_real_patch_roundtrip(model):
    from transformers import AutoProcessor

    p = AutoProcessor.from_pretrained(model, local_files_only=True)
    raw = np.random.default_rng(19).integers(0, 256, (5, 128, 256, 3), dtype=np.uint8)
    batch = p.video_processor(videos=[raw], do_sample_frames=False, return_tensors="pt")
    frames = list(
        recover(
            batch.pixel_values_videos.numpy(), batch.video_grid_thw[0].tolist(), p.video_processor
        )
    )
    np.testing.assert_array_equal(
        np.stack([np.asarray(i) for i in frames]), raw[[0, 1, 2, 3, 4, 4]]
    )
    im = np.concatenate([raw[0], raw[1]], axis=0)
    batch = p.image_processor(images=[Image.fromarray(im)], return_tensors="pt")
    ims = list(
        recover(batch.pixel_values.numpy(), batch.image_grid_thw[0].tolist(), p.image_processor)
    )
    np.testing.assert_array_equal(np.asarray(ims[0]), im)


@pytest.mark.inference
def test_real_answers(clip, still):
    weights = local("DIDITSEE_WEIGHTS")
    args = dict(backend="transformers", model=weights, offline=True, generate=True, max_tokens=10)
    r = inspect_image(still, question="What color is this image? One word.", **args)
    assert "red" in r.runs[0]["answer"].lower()
    runs = inspect_video(
        clip, frames=4, evidence=[(0.3, 0.4)], replay="cover", question="Are there colors?", **args
    ).runs
    assert all(r["answer"] for r in runs)
    assert [r["coverage"] for r in runs] == [0.0, 1.0]


@pytest.mark.vllm
def test_vllm(model, clip, still):
    if not os.getenv("DIDITSEE_VLLM"):
        pytest.skip("Set DIDITSEE_VLLM=1 in a vLLM environment")
    for fn, file, options in [(inspect_video, clip, {"frames": 5}), (inspect_image, still, {})]:
        traces = [
            fn(file, backend=b, model=model, offline=True, **options)
            for b in ("transformers", "vllm")
        ]
        diff = compare(*traces).data["diff"]
        assert diff["same_order"] and diff["grid"]
        assert diff["prompt_sha256"] and diff["normalized_bf16_sha256"]
        if traces[1].runs[0]["dtype"] == "uint8":
            assert not diff["bf16_sha256"] and not diff["tensor_sha256"]
            assert traces[0].assets["processed"] == traces[1].assets["processed"]
            assert "Uint8" in traces[1].runs[0]["adjustment"]
        else:
            assert diff["bf16_sha256"]


@pytest.mark.hf
def test_capture_matches_real_input(model, clip, still):
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata

    from diditsee import inspect_batch
    from diditsee.media import Source
    from diditsee.qwen import format_prompt

    p = AutoProcessor.from_pretrained(model, local_files_only=True)
    with Image.open(still) as im:
        batch = p(images=[im], text=[format_prompt(p, "image", "What?")], return_tensors="pt")
    a = inspect_batch(still, batch, p)
    b = inspect_image(still, model=model, backend="transformers", question="What?", offline=True)
    assert compare(a, b).data["diff"]["tensor_sha256"]
    raw, _ = Source.load(clip).read({0, 3, 6, 11}, [], 128, 2)
    frames = np.stack([np.asarray(i) for i in raw.values()])
    ids = [0, 3, 6, 11]
    batch = p(
        videos=[frames],
        text=[format_prompt(p, "video", "What?")],
        return_tensors="pt",
        video_metadata=[VideoMetadata(total_num_frames=12, fps=10, frames_indices=ids.copy())],
        do_sample_frames=False,
    )
    before = batch["pixel_values_videos"].clone()
    a = inspect_batch(clip, batch, p, frame_indices=ids, evidence=[(0.3, 0.4)], preview_limit=2)
    assert "3" in a.assets["source"] and a.runs[0]["coverage"] == 1.0
    assert batch["pixel_values_videos"].equal(before)
    batch["pixel_values_videos"][0, 0] += 1
    b = inspect_batch(clip, batch, p, frame_indices=ids)
    assert compare(a, b).data["diff"]["tensor_sha256"] is False
    with pytest.raises(ValueError, match="frame_indices"):
        inspect_batch(clip, batch, p)
    with pytest.raises(ValueError, match="ordered"):
        inspect_batch(clip, batch, p, frame_indices=[2, 8, 1])
