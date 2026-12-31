import base64
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from diditsee import Event, Report, compare, inspect_image, inspect_media, inspect_video


def test_preview(clip):
    a = inspect_video(clip, frames=3, evidence=[(0.3, 0.4, "flash")], replay="cover")
    assert a.source["duration"] == pytest.approx(1.2)
    assert a.source["fps"] == 10 and not a.source["vfr"]
    left, right = a.runs
    assert left["indices"] == [0, 5, 11]
    assert right["indices"] == [0, 3, 11]
    assert "tokens" not in left and left["coverage"] == 0 and right["coverage"] == 1
    assert a.data["diff"]["only_b"] == [3]
    assert a.data["diff"]["jaccard"] == 0.5
    assert a.data["diff"]["tensor_sha256"] is None


def test_timestamps_use_pts(vfr):
    a = inspect_video(vfr, frames=3, evidence=[(0.16, 0.2)])
    assert a.source["times"] == [0, 0.04, 0.16, 1.08, 1.1, 1.15]
    assert a.runs[0]["indices"] == [0, 2, 5]
    assert a.runs[0]["coverage"] == 1
    assert a.source["vfr"]
    assert len(a.assets["source"]) == 6


def test_bounded_previews_keep_samples(clip):
    a = inspect_video(clip, frames=3, preview_limit=2, thumb_edge=64, evidence=[Event(0.6, 0.7)])
    assert {int(i) for i in a.assets["source"]} == {0, 5, 6, 11}
    j = Image.open(io.BytesIO(base64.b64decode(a.assets["source"]["6"])))
    assert j.size == (64, 32)
    assert j.getpixel((5, 3)) == pytest.approx((66, 189, 88), abs=4)


def test_image(still):
    report = inspect_image(still, max_edge=160)
    assert report.source["width"] == 352
    assert report.runs[0]["input_size"] == [160, 102]
    assert len(report.assets["processed"][0]) == 1
    with pytest.raises(ValueError):
        inspect_video(still)


def test_exif(tmp_path):
    im = Image.new("RGB", (88, 100))
    exif = Image.Exif()
    exif[274] = 6
    im.save(tmp_path / "portrait.jpg", exif=exif)
    assert inspect_image(tmp_path / "portrait.jpg").runs[0]["input_size"] == [100, 88]


def test_repeats(clip):
    run = inspect_video(clip, frames=18).runs[0]
    assert run["repeats"] == 6 and run["skipped"] == 0 and run["unique"] == 12


def test_safe_export_and_two_traces(clip, tmp_path):
    marker = '</script><script>alert(1)</script> 🐦 & "'
    r = inspect_media(clip, question=marker, evidence=[(0, 0.4, marker)], replay="cover")
    html = r.save(tmp_path / "nested" / "trace.html")
    plain = r.save(tmp_path / "a.json")
    assert marker not in html.read_text(encoding="utf-8")
    assert str(tmp_path) not in r.to_json()
    assert "assets" not in json.loads(r.to_json())
    assert Report.load(html).data == Report.load(plain).data == r.data
    assert Report.load(html).assets == r.assets
    assert compare(html, html, run_b=1).runs == r.runs
    assert compare(plain, plain).data["diff"]["same_order"]
    assert compare(plain, plain).assets["source"] == {}
    with pytest.raises(ValueError):
        r.save(tmp_path / "test.txt")
    with pytest.raises(ValueError):
        compare(plain, plain, run_a=3)


def test_compare_sources(clip, vfr):
    a = inspect_media(clip)
    assert compare(a, a).data["diff"]["jaccard"] == 1.0
    with pytest.raises(ValueError, match="identical"):
        compare(a, inspect_media(vfr))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(frames=0),
        dict(frames=769),
        dict(sampling="native"),
        dict(backend="wrong"),
        dict(replay="cover"),
        dict(replay="timestamps"),
        dict(replay="other"),
        dict(max_edge=0),
        dict(preview_limit=1),
        dict(thumb_edge=9),
        dict(question=""),
        dict(generate=True),
        dict(model="no"),
        dict(evidence=[(0.2, 2.0)]),
    ],
)
def test_reject_invalid(clip, kwargs):
    with pytest.raises(ValueError):
        inspect_media(clip, **kwargs)


def test_local_only(still):
    with pytest.raises(ValueError):
        inspect_media("https://invalid.example/clip.mp4")
    with pytest.raises(ValueError):
        inspect_media(still, frames=1)
    assert Path(still).is_file()


def test_sweep_matches_real_runs(clip):
    from diditsee import sweep

    budgets = [1, 2, 4, 6, 12, 24]
    for row in sweep(clip, [(0.1, 0.2), (0.4, 0.6)], budgets):
        run = inspect_video(clip, evidence=[(0.1, 0.2), (0.4, 0.6)], frames=row["selected"]).runs[0]
        assert all(run[key] == value for key, value in row.items())
    with pytest.raises(ValueError):
        sweep(clip, [])
    with pytest.raises(ValueError):
        sweep(clip, [(0.1, 0.2)], [0])
