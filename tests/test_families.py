"""Real processor, capture and generation checks using local model directories."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from diditsee import compare, inspect_batch, inspect_image, inspect_video
from diditsee.dense import recover_views
from diditsee.engine import prompt_for
from diditsee.media import Source

NEW = ("smolvlm2", "internvl", "llava", "florence")
VIDEO = NEW[:-1]
pytestmark = pytest.mark.multivlm


def checkpoint(alias):
    key = "DIDITSEE_" + alias.upper()
    path = os.getenv(key)
    if not path:
        pytest.skip(f"Set {key} to a local processor directory")
    assert Path(path).is_dir()
    return path


@pytest.mark.hf
@pytest.mark.parametrize("alias", NEW)
def test_capture_image_tiles(alias, still):
    path = checkpoint(alias)
    from transformers import AutoProcessor

    p = AutoProcessor.from_pretrained(path, local_files_only=True)
    q = "<CAPTION>" if alias == "florence" else "Name the color."
    prompt = prompt_for(p, "image", q)
    with Image.open(still) as im:
        batch = p(images=[im], text=[prompt], return_tensors="pt")
    before = batch.pixel_values.clone()
    r = inspect_batch(still, batch, p)
    run = r.runs[0]
    assert run["family"] == alias
    assert run["tokens"] == batch.input_ids[0].tolist().count(p.image_token_id) > 0
    assert len(r.assets["processed"][0]) == run["view_count"]
    assert 0 <= run["global_view"] < run["view_count"]
    assert run["view_count"] > 1 or alias == "florence"
    assert batch.pixel_values.equal(before)
    other = inspect_image(still, model=path, backend="transformers", offline=True, question=q)
    diff = compare(r, other).data["diff"]
    assert diff["prompt_sha256"] and diff["tensor_sha256"] and diff["auxiliary_sha256"]
    batch["input_ids"] = batch.input_ids.clone()
    batch.input_ids[batch.input_ids == p.image_token_id] = 0
    with pytest.raises(ValueError, match="placeholders"):
        inspect_batch(still, batch, p)


@pytest.mark.hf
@pytest.mark.parametrize("alias", VIDEO)
def test_capture_video_and_colors(alias, clip):
    path = checkpoint(alias)
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata

    p = AutoProcessor.from_pretrained(path, local_files_only=True)
    prompt = prompt_for(p, "video", "Color?")
    ids = [0, 5, 11]
    meta = VideoMetadata(total_num_frames=12, duration=1.2, fps=10, frames_indices=ids.copy())
    raw, _ = Source.load(clip).read(set(ids), [], 128, 2)
    frames = np.stack([np.asarray(raw[i]) for i in ids])
    videos = [[frames]] if alias == "smolvlm2" else [frames]
    kwargs = {"size": {"width": 448, "height": 448}} if alias == "internvl" else {}
    batch = p(
        videos=videos,
        text=[prompt],
        return_tensors="pt",
        video_metadata=[meta],
        do_sample_frames=False,
        **kwargs,
    )
    r = inspect_batch(clip, batch, p, frame_indices=ids)
    row = r.runs[0]
    assert row["tokens"] == {"smolvlm2": 192, "internvl": 768, "llava": 589}[alias]
    assert row["time_collisions"] == int(alias == "smolvlm2")
    if alias == "smolvlm2":
        assert [g["timestamp"] for g in row["groups"]] == [0, 0, 1]
        assert row["max_error"] == pytest.approx(0.5)
    else:
        assert row["max_error"] is None
    inputs = batch["pixel_values_videos" if alias == "llava" else "pixel_values"]
    views = inputs if inputs.ndim == 4 else inputs[0]
    recovered = list(recover_views(views.numpy(), p.video_processor))
    for actual, orig in zip(recovered, frames, strict=True):
        # Away from the center boundary and letterbox, flat colors should round-trip.
        x, y = actual.width // 4, actual.height // 2
        np.testing.assert_allclose(actual.getpixel((x, y)), orig[32, 32], atol=1)
    paired = inspect_video(
        clip,
        backend="transformers",
        model=path,
        offline=True,
        frames=3,
        sampling="uniform",
        question="Color?",
    )
    assert paired.runs[0]["indices"] == ids
    assert compare(r, paired).data["diff"]["tensor_sha256"]
    assert ("adjustment" in paired.runs[0]) == (alias == "internvl")
    with pytest.raises(ValueError, match="frame_indices"):
        inspect_batch(clip, batch, p, frame_indices=ids[:-1])


@pytest.mark.hf
@pytest.mark.parametrize("alias", VIDEO)
def test_native_sampling_and_replay(alias, clip):
    path = checkpoint(alias)
    r = inspect_video(
        clip,
        backend="transformers",
        model=path,
        offline=True,
        frames=3,
        evidence=[(0.3, 0.4)],
        replay="cover",
    )
    assert (
        r.runs[0]["indices"] == {"internvl": [2, 6, 10], "llava": [0, 4, 8], "smolvlm2": [0]}[alias]
    )
    assert r.runs[1]["coverage"] == 1 and r.runs[0]["coverage"] == 0
    assert r.runs[0]["tokens"] == r.runs[1]["tokens"]
    assert not r.data["diff"]["tensor_sha256"]


@pytest.mark.hf
def test_unsupported_paths(clip, still):
    f = checkpoint("florence")
    opts = dict(backend="transformers", model=f, offline=True)
    with pytest.raises(ValueError, match="still"):
        inspect_video(clip, **opts)
    with pytest.raises(ValueError, match="Florence"):
        inspect_image(still, question="Unrestricted chat", **opts)
    with pytest.raises(ValueError, match="Qwen only"):
        inspect_image(still, backend="vllm", model=f, offline=True)
    ocr = inspect_image(still, question="<OCR>", **opts)
    assert "text in the image" in ocr.runs[0]["prompt"]


@pytest.mark.inference
@pytest.mark.parametrize("alias", (*NEW, "qwen3vl"))
def test_real_image_generation(alias, tmp_path):
    if not os.getenv("DIDITSEE_RUN_WEIGHTS"):
        pytest.skip("Set DIDITSEE_RUN_WEIGHTS=1 to load local weights")
    model = checkpoint(alias)
    image = tmp_path / "input.png"
    Image.new("RGB", (256, 128), (255, 0, 0)).save(image)
    q = "<CAPTION>" if alias == "florence" else "What color is this? Answer with one word."
    r = inspect_image(
        image,
        backend="transformers",
        model=model,
        offline=True,
        generate=True,
        question=q,
        max_tokens=12,
        replay="blind" if alias == "florence" else None,
    )
    assert "red" in r.runs[0]["answer"].lower()
    if alias == "florence":
        assert r.runs[1]["answer"] and r.data["probe"]["decisions"]
        assert r.data["diff"]["prompt_sha256"] and not r.data["diff"]["tensor_sha256"]


@pytest.mark.hf
def test_budget_stops_before_loading_weights(still, monkeypatch, tmp_path):
    from diditsee import Report, engine
    from diditsee.cli import main

    def forbidden(*args, **kwargs):
        pytest.fail("Generation must be skipped when prompt length exceeds the limit")

    path = checkpoint("llava")
    monkeypatch.setattr(engine, "generate", forbidden)
    out = tmp_path / "blocked.html"
    status = main(
        [
            "inspect",
            str(still),
            "--model",
            path,
            "--offline",
            "--generate",
            "--replay",
            "blind",
            "--max-prompt-tokens",
            "16",
            "-o",
            str(out),
        ]
    )
    assert status == 2
    r = Report.load(out)
    assert all(run["over_budget"] and "answer" not in run for run in r.runs)
    assert "probe" not in r.data


@pytest.mark.hf
def test_capture_original_internvl_layout(clip):
    path = checkpoint("internvl")
    from transformers import AutoProcessor

    p = AutoProcessor.from_pretrained(path, local_files_only=True)
    text = prompt_for(p, "video", "What color?")
    frames = np.zeros((3, 64, 128, 3), dtype=np.uint8)
    batch = p(videos=[frames], text=[text], do_sample_frames=False, return_tensors="pt")
    run = inspect_batch(clip, batch, p, frame_indices=[0, 4, 9]).runs[0]
    assert run["processed_size"] == [384, 384]
    assert "layout_warning" in run and "adjustment" not in run
