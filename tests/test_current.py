"""Real revision-pinned processor and checkpoint integration tests, explicitly opt-in."""

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from diditsee import diff_inputs, inspect_image, trace_request
from diditsee.catalog import TRACE_MODELS
from diditsee.loaders import encode, load_processor
from diditsee.vision import unpack

EX = Path(__file__).resolve().parents[1] / "examples/inputs"
VISION = [k for k, m in TRACE_MODELS.items() if m.media != "text"]


def path_for(alias):
    value = os.getenv("DIDITSEE_" + alias.upper())
    if not value:
        pytest.skip(f"Set DIDITSEE_{alias.upper()} to the pinned local snapshot")
    if alias == "qwen4" and not os.getenv("DIDITSEE_ALLOW_QWEN4_CODE"):
        pytest.skip("Opt in to the reviewed Qwen4 Python files")
    return value


def processor(k):
    spec = TRACE_MODELS[k]
    return load_processor(
        path_for(k), spec.revision, True, k == "qwen4", text_only=spec.media == "text"
    )


@pytest.mark.hf
@pytest.mark.parametrize("k", TRACE_MODELS)
def test_current_chat(k):
    p = processor(k)
    t = trace_request(EX / "question.txt", processor=p, model=k)
    assert "7 plus 6" in t["text"]
    r = trace_request(EX / "agent.json", model=k, processor=p, require=["6811: HOLD"], context=40)
    assert r["length"] > 40 and r["anchors"][0]["status"] == "cut"
    assert r["tool_effect"] == ("unchanged" if k == "docling" else "changed")
    assert ("tool_declarations_no_effect" in r["issues"]) == (k == "docling")


@pytest.mark.hf
@pytest.mark.parametrize("k", VISION)
def test_two_real_pages(k):
    pytest.importorskip("pypdfium2")
    p = processor(k)
    a, b = [
        trace_request(EX / "shipments.pdf", pages=pages, model=k, processor=p)
        for pages in ([1, 2], [2, 1])
    ]
    diff = diff_inputs(a, b)
    assert a["visual"] > 0 and a["visual"] == b["visual"]
    assert diff["media_order"] and diff["same_ids"] and diff["tensors"] == ["pixel_values"]


@pytest.mark.hf
@pytest.mark.parametrize("k", VISION)
def test_current_image(k, tmp_path):
    from diditsee.qwen import recover

    img = Image.new("RGB", (352, 224), "red")
    img.paste((0, 0, 255), (176, 0, 352, 112))
    img.paste((0, 255, 0), (0, 112, 176, 224))
    path = tmp_path / "colors.png"
    img.save(path)
    p = processor(k)
    batch = encode(
        p,
        [
            {
                "role": "user",
                "content": [{"type": "image", "image": img}, {"type": "text", "text": "Color?"}],
            }
        ],
    )
    if k == "sico":
        view = next(
            recover(
                batch["pixel_values"].numpy(),
                batch["image_grid_thw"][0].tolist(),
                p.image_processor,
            )
        )
    else:
        _, views = unpack(k, p, batch)
        view = views[-1 if k == "docling" else 0]
    for x, y in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]:
        np.testing.assert_allclose(
            view.getpixel((int(x * view.width), int(y * view.height))),
            img.getpixel((int(x * 352), int(y * 224))),
            atol=2,
        )
    r = inspect_image(
        path,
        model=path_for(k),
        backend="transformers",
        offline=True,
        trust_remote_code=k == "qwen4",
        question="Color?",
    )
    assert r.runs[0]["tokens"] == batch["input_ids"][0].tolist().count(p.image_token_id) > 0
    assert r.runs[0]["processed_size"] == list(view.size)


@pytest.mark.inference
@pytest.mark.parametrize("k", ["minicpm", "sico", "lfm3vl", "lfm3"])
def test_recent_generation(k):
    if not os.getenv("DIDITSEE_RUN_WEIGHTS"):
        pytest.skip("Opt in to weight loading")
    path = path_for(k)
    if k == "lfm3":
        r = trace_request(
            EX / "question.txt", model=path, offline=True, generate=True, max_tokens=12
        )
        assert r["generated_ids"] and r["answer"]
    else:
        assert Path(path, "model.safetensors").exists()
        r = inspect_image(
            EX.parent / "beacon.png",
            model=path,
            backend="transformers",
            offline=True,
            max_edge=384,
            generate=True,
            replay="blind",
            max_tokens=14,
            question="What color is the cable car? One word.",
        )
        assert r.runs[0]["answer"] and r.data["probe"]["decisions"]
        assert r.data["diff"]["prompt_sha256"] and not r.data["diff"]["tensor_sha256"]


@pytest.mark.hf
def test_context_cli(tmp_path):
    import json

    from diditsee.cli import main

    path = path_for("gemma4")
    output = tmp_path / "p.html"
    saved = tmp_path / "p.json"
    pytest.importorskip("pypdfium2")
    args = [
        "trace",
        str(EX / "shipments.pdf"),
        "--model",
        path,
        "--offline",
        "--pages",
        "1,2",
        "--against-pages",
        "2,1",
        "--fail-on-change",
        "--context",
        "32",
        "--generate",
        "--json",
        str(saved),
        "-o",
        str(output),
    ]
    assert main(args) == 2
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert data["diff"]["media_order"] and data["diff"]["same_ids"]
    assert all("answer" not in r and "split_visual_block" in r["issues"] for r in data["runs"])
