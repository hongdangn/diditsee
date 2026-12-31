import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from diditsee import (
    audit_batch,
    audit_row,
    capture_inputs,
    context_report,
    diff_inputs,
    save_diagnostic,
)
from diditsee.cli import main
from diditsee.diagnostics import training_data
from diditsee.requests import read_request

ROOT = Path(__file__).resolve().parents[1] / "examples"


class Characters:
    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def capture(text, **kwargs):
    return capture_inputs({"input_ids": [list(map(ord, text))]}, tokenizer=Characters(), **kwargs)


def test_sections():
    a = capture("0###123", image_token_id=35, context=5, reserve=3, require=["0", "123", "9"])
    assert a["window"] == [0, 2] and a["lost"] == 2 and a["visual"] == 3
    assert [i["status"] for i in a["anchors"]] == ["kept", "cut", "absent"]
    assert "split_visual_block" in a["issues"]
    b = capture("0###123", image_token_id=35, context=3, truncate="left", require="123")
    assert b["kept"] == "123" and b["lost"] == 3
    assert "split_visual_block" not in b["issues"]
    assert diff_inputs(a, b)["same_inputs"]


@pytest.mark.parametrize(
    "args", [dict(context=1, reserve=1), dict(reserve=10), dict(truncate="start"), dict(require="")]
)
def test_bad_options(args):
    with pytest.raises(ValueError):
        capture("x", **args)


def test_prefix_or_change():
    x = capture("AB")
    y = capture("ABC")
    assert diff_inputs(x, y)["first"] == 2
    assert diff_inputs(y, capture("ABD"))["prefix"] == 2
    assert diff_inputs(x, x)["first"] is None


def test_generic_capture():
    batch = {"input_ids": np.array([[2, 3]]), "pixel_values": np.arange(6).reshape(1, 2, 3)}
    a = capture_inputs(batch)
    for arr in [
        batch["pixel_values"].astype("float32"),
        batch["pixel_values"][:, ::-1],
        batch["pixel_values"].reshape(2, 3),
    ]:
        b = capture_inputs({**batch, "pixel_values": arr})
        d = diff_inputs(a, b)
        assert d["same_ids"] and not d["same_inputs"] and d["tensors"] == ["pixel_values"]
    assert batch["pixel_values"][0, 0, 0] == 0
    with pytest.raises(ValueError):
        capture_inputs({"input_ids": [[1], [2]]})


def test_export_diff(tmp_path):
    a = capture("A</script><b>X</b>")
    b = capture("B")
    a["media"] = [dict(sha256="a", width=2, height=3, preview="XYZ")]
    left = save_diagnostic(context_report(a), tmp_path / "a.json")
    right = save_diagnostic(context_report(b), tmp_path / "b.json")
    assert "preview" not in left.read_text(encoding="utf-8")
    html = tmp_path / "view.html"
    assert main(["diff", str(left), str(right), "--fail-on-change", "-o", str(html)]) == 2
    assert "</script><b>" not in html.read_text(encoding="utf-8")
    assert main(["diff", str(left), str(left), "--fail-on-change", "--force", "-o", str(html)]) == 0


def test_local_images(tmp_path):
    im = tmp_path / "still.png"
    Image.new("RGB", (3, 2)).save(im)
    p = tmp_path / "req.json"
    for ref in ["still.png", "../x.png", "https://example.org/x", str(im.resolve())]:
        p.write_text(
            json.dumps(
                [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": ref}}]}]
            ),
            encoding="utf-8",
        )
        if ref == "still.png":
            _, _, media = read_request(p)
            assert media[0][1].size == (3, 2)
        else:
            with pytest.raises(ValueError):
                read_request(p)


@pytest.mark.parametrize(
    "bad",
    [
        {"input_ids": [1, 2], "labels": [1]},
        {"input_ids": [True], "labels": [1]},
        {"input_ids": [1], "labels": [-1]},
        {"input_ids": [1], "labels": [1], "attention_mask": [2]},
        {"input_ids": [1], "labels": [1], "expected_mask": []},
        {"input_ids": [1]},
    ],
)
def test_invalid_mask(bad):
    with pytest.raises(ValueError):
        audit_row(bad)


def test_shifted_and_padding():
    row = dict(input_ids=[1, 2, 3], labels=[1, -100, -100])
    assert audit_row(row)["targets"] == 0
    row.update(labels=[1, 2, 3], attention_mask=[0, 1, 1])
    result = audit_row(row, visual_ids=[3])
    assert result["targets"] == 1
    assert set(result["issues"]) == {
        "labeled_padding",
        "labeled_visual_token",
        "target_after_padding",
    }


def test_collator_batch():
    ids = np.arange(8).reshape(2, 4)
    batch = dict(input_ids=ids, labels=ids.copy(), expected_mask=[[0, 1, 1, 0], [0, 1, 0, 0]])
    batch["labels"][1] = [-100, -100, 9, -100]
    a, b = audit_batch(batch)
    assert a["issues"]["unexpected_target"]["first"] == 3
    assert set(b["issues"]) == {"label_id_mismatch", "missing_target", "unexpected_target"}
    assert batch["labels"][1, 1] == -100
    with pytest.raises(ValueError):
        audit_batch({**batch, "attention_mask": [[1]]})


def test_dataset_gate(tmp_path):
    p = ROOT / "inputs/train.jsonl"
    report = training_data(p, limit=1)
    assert report["rows"] == 4 and report["failed"] == 2 and report["examples"][0]["line"] == 2
    html = tmp_path / "labels.html"
    args = ["audit", str(p), "-o", str(html)]
    assert main([*args, "--check"]) == 2
    assert main(args) == 1 and main([*args, "--force"]) == 0
    malformed = tmp_path / "bad.jsonl"
    malformed.write_text(p.read_text(encoding="utf-8") + "\n{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Line 6"):
        training_data(malformed, limit=1)


def test_pdf_pages():
    pytest.importorskip("pypdfium2")
    path = ROOT / "inputs/shipments.pdf"
    _, _, media = read_request(path, pages=[2, 1])
    assert [item[0] for item in media] == ["Page 2", "Page 1"]
    assert media[0][1].size == (800, 600)
    with pytest.raises(ValueError):
        read_request(path, pages=[0])


def test_saved_measurements():
    from diditsee.catalog import TRACE_MODELS

    matrix = json.loads((ROOT / "matrix.json").read_text(encoding="utf-8"))
    assert set(matrix) == set(TRACE_MODELS)
    for k, r in matrix.items():
        assert r["revision"] == TRACE_MODELS[k].revision
        if TRACE_MODELS[k].media != "text":
            assert r["same_ids"] and r["changed_tensors"] == ["pixel_values"]
            assert len(set(r["pixel_hashes"])) == 2 and len(set(r["prompt_hashes"])) == 1
    assert matrix["docling"]["tool_effect"] == "unchanged"
    assert matrix["deepseek"]["agent_ids"] == 403


@pytest.mark.parametrize("name", ["tools", "labels", "budget", "order"])
def test_saved_diagnostics(name):
    expected = json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))
    text = (ROOT / (name + ".html")).read_text(encoding="utf-8")
    payload = json.loads(text.split('id="data">')[1].split("</script>")[0])
    for run in payload.get("runs", []):
        for m in run["media"]:
            assert m.pop("preview")
    assert expected == payload
    if name == "order":
        a, b = expected["runs"]
        assert a["ids"] == b["ids"] and len(a["ids"]) == 983
        assert (a["answer"], b["answer"]) == ("HOLD", "CLEARED")
        assert diff_inputs(a, b) == expected["diff"]
    if name == "labels":
        assert payload == training_data(ROOT / "inputs/train.jsonl")


def test_precision_gate(tmp_path):
    a, b = [ROOT / f"precision-{s}.json" for s in ("transformers", "vllm")]
    out = tmp_path / "diff.html"
    cmd = ["compare", str(a), str(b), "-o", str(out), "--fail-on-change", "--force"]
    assert main(cmd) == 2
    assert main([*cmd, "--precision", "bf16"]) == 2
    assert main([*cmd, "--precision", "normalized-bf16"]) == 0


@pytest.mark.hf
def test_model_code_default():
    pytest.importorskip("transformers")
    from diditsee.catalog import MODELS
    from diditsee.loaders import load_processor

    with pytest.raises(ValueError, match="trust-remote-code"):
        load_processor(MODELS["qwen4"].repo, None, True)
    with pytest.raises(ValueError, match="pinned"):
        load_processor(MODELS["qwen4"].repo, "main", True, True)
