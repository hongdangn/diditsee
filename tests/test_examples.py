"""Check every bundled result against its encoded media and measured traces."""

from pathlib import Path

import pytest

from diditsee import Report, compare, sweep
from diditsee.cli import main
from diditsee.media import digest

HERE = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("name", ["demo", "image", "clock"])
def test_demo_files(name):
    doc = Report.load(HERE / (name + ".html"))
    assert digest(HERE / doc.source["name"]) == doc.source["sha256"]
    assert doc.assets["source"]
    for r, photos in zip(doc.runs, doc.assets["processed"], strict=True):
        assert r["selected"] == len(photos)
        assert all(str(i) in doc.assets["source"] for i in r["indices"])
    if name == "demo":
        assert doc.data == Report.load(HERE / "transformers.json").data
        assert [r["coverage"] for r in doc.runs] == [0, 1]
        assert [r["tokens"] for r in doc.runs] == [336, 336]
        assert [r["answer"] for r in doc.runs] == ["OFF", "OFF"]
    if name == "clock":
        assert doc.data == Report.load(HERE / "clock.json").data
        assert doc.data["diff"]["tensor_sha256"]
        assert [r["max_error"] for r in doc.runs] == pytest.approx([0.625, 0.025])


def test_cross_backend_precision(tmp_path):
    a, b = HERE / "transformers.json", HERE / "vllm.json"
    diff = compare(a, b).data["diff"]
    assert diff["same_order"] and diff["prompt_sha256"]
    assert diff["bf16_sha256"] and not diff["tensor_sha256"]
    cmd = ["compare", str(a), str(b), "--fail-on-change", "-o", str(tmp_path / "pair.html")]
    assert main(cmd) == 2
    assert main([*cmd, "--force", "--precision", "bf16"]) == 0


def test_budget_nonmonotonic():
    rows = sweep(HERE / "summit.mp4", [(3.875, 4.125)], [3, 4, 7, 8, 16, 32, 64])
    assert [r["coverage"] for r in rows] == [1, 0, 1, 0, 0, 0, 1]


@pytest.mark.parametrize("alias", ["internvl", "smolvlm2", "llava", "florence", "qwen", "qwen3vl"])
def test_pixel_tests(alias):
    import math

    from diditsee import MODELS

    pair = Report.load(HERE / "probes" / f"{alias}.html")
    assert pair.data == Report.load(HERE / "probes" / f"{alias}.json").data
    assert digest(HERE / pair.source["name"]) == pair.source["sha256"]
    a, b = pair.runs
    assert a["model"] == MODELS[alias].repo.split("/")[-1]
    assert b["control"] and a["answer"] and b["answer"]
    for key in ("prompt_sha256", "same_order", "tensor_shape"):
        assert pair.data["diff"][key]
    assert not pair.data["diff"]["tensor_sha256"]
    assert len(pair.assets["processed"]) == 2
    if alias != "florence":
        assert (
            a["indices"]
            == {
                "qwen": [0, 96, 191],
                "qwen3vl": [0, 96, 191],
                "internvl": [32, 96, 160],
                "smolvlm2": [24, 96, 168],
                "llava": [0, 64, 128],
            }[alias]
        )
        assert a["covered"] == int(alias != "llava")
    rows = pair.data["probe"]["decisions"]
    assert rows and not any(row["diverged"] for row in rows[:-1])
    for row in rows:
        assert 0 < row["original"] <= 1 and 0 < row["control"] <= 1
        assert row["bits"] == pytest.approx(math.log2(row["original"] / row["control"]))
    if alias == "internvl":
        assert rows[-1]["step"] == 5
        assert rows[-1]["bits"] == pytest.approx(4.359, abs=0.001)
    if alias == "florence":
        assert rows[0]["step"] == 2


def test_view_order_and_collision_counts():
    r = Report.load(HERE / "tiles.html")
    assert [a["view_count"] for a in r.runs] == [13, 3]
    assert [a["global_view"] for a in r.runs] == [12, 0]
    assert [a["tokens"] for a in r.runs] == [832, 2052]
    c = Report.load(HERE / "collisions.html").runs[0]
    assert c["repeats"] == 2 and c["time_collisions"] == 3
    assert c["max_error"] == pytest.approx(1.15)
