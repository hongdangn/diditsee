"""Opt-in Playwright tests of the files as opened by users. No web server."""

import json
import os

import pytest

from diditsee import compare, inspect_image, inspect_video
from diditsee.cli import main

pytestmark = pytest.mark.browser


@pytest.fixture()
def page():
    if not os.getenv("DIDITSEE_BROWSER"):
        pytest.skip("Enable with DIDITSEE_BROWSER=1 and install Playwright Chromium")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("DIDITSEE_CHROMIUM"))
        p = browser.new_page(viewport={"width": 1366, "height": 910})
        p.set_default_timeout(5000)
        errors = []
        p.on("pageerror", lambda err: errors.append(str(err)))
        p.on(
            "request",
            lambda req: errors.append(req.url) if req.url.startswith(("http:", "https:")) else None,
        )
        p.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        yield p
        browser.close()
        assert not errors


def test_player(page, clip, tmp_path):
    report = inspect_video(clip, frames=3, evidence=[(0.3, 0.4, "flash")], replay="cover")
    page.goto(report.save(tmp_path / "r.html").as_uri())
    assert "Missed" in page.locator("#events").inner_text()
    assert page.locator(".tile").count() == 3
    page.locator("#modes button").last.click()
    assert "Hit" in page.locator("#events").inner_text()
    page.locator(".event").click()
    assert "#3 " in page.locator("#rightTag").inner_text()
    page.keyboard.press("a")
    assert "Missed" in page.locator("#events").inner_text()
    page.locator("#next").click()
    assert "#4 " in page.locator("#leftTag").inner_text()
    page.locator("#prev").click()
    page.locator("#play").click()
    page.wait_for_timeout(130)
    assert page.locator("#clock").text_content() != "0.300s"
    page.locator("#prev").click()
    page.locator("#left").click()
    assert page.locator("dialog").is_visible()
    page.keyboard.press("Escape")
    assert not page.locator("dialog").is_visible()
    page.get_by_role("button", name="Skipped", exact=True).click()
    assert page.locator(".tile").count() == 9
    page.get_by_role("button", name="Compare", exact=True).click()
    assert "50.0%" in page.locator("#details").inner_text()
    page.get_by_role("button", name="Input", exact=True).click()
    assert "File SHA-256" in page.locator("#details").inner_text()
    page.set_viewport_size({"width": 375, "height": 800})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with page.expect_download() as capture:
        page.locator("#download").click()
    assert json.loads(capture.value.path().read_text(encoding="utf-8")) == report.data


def test_live_events(page, clip, vfr, tmp_path):
    report = inspect_video(clip, frames=3)
    page.goto(report.save(tmp_path / "r.html").as_uri())
    page.locator("#addEvent").click()
    page.get_by_label("Start (s)", exact=True).fill("0.21")
    page.get_by_label("End (s)", exact=True).fill("0.41")
    page.get_by_label("Event label").fill("</script><script>alert(1)</script>")
    page.get_by_role("button", name="Add event").click()
    assert "Miss" in page.locator("#details table").inner_text()
    assert page.locator(".budget button").count() == 11
    assert page.locator(".budget .full").first.inner_text() == "4"
    assert "frames 4" in page.locator(".result").inner_text()
    with page.expect_download() as result:
        page.get_by_role("button", name="Save events").click()
    path = tmp_path / "events.json"
    result.value.save_as(path)
    args = [
        "--frames",
        "4",
        "--events",
        str(path),
        "--fail-on-miss",
        "-o",
        str(tmp_path / "new.html"),
        "--force",
    ]
    assert main(["inspect", str(clip), *args]) == 0
    assert main(["inspect", str(vfr), *args]) == 1
    page.get_by_role("button", name="Remove", exact=True).click()
    assert page.locator(".budget").count() == 0


def test_image_and_json(page, still, tmp_path):
    r = inspect_image(still, question="</script><script>throw Error()</script>")
    page.goto(r.save(tmp_path / "photo.html").as_uri())
    assert not page.locator("#transport").is_visible()
    assert page.locator("#left").evaluate("(im)=>im.naturalWidth") == 352
    assert "throw Error" in page.locator("#details").inner_text()
    path = r.save(tmp_path / "trace.json")
    page.goto(compare(path, path).save(tmp_path / "json.html").as_uri())
    assert "Metadata only" in page.locator("#warnings").inner_text()


def test_shipped_reports(page):
    from pathlib import Path

    here = Path(__file__).resolve().parents[1] / "examples"
    for width in [1366, 390]:
        page.set_viewport_size({"width": width, "height": 860})
        page.goto((here / "demo.html").as_uri())
        assert "Missed" in page.locator("#events").inner_text()
        assert page.locator("#left").evaluate("im=>im.naturalWidth") == 640
        assert page.locator("#right").evaluate("im=>im.naturalWidth") == 384
        page.keyboard.press("b")
        assert "Hit" in page.locator("#events").inner_text()
        assert "#98 " in page.locator("#rightTag").inner_text()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.locator("#addEvent").click()
        assert page.locator(".budget .full").first.inner_text() == "3"
        assert page.locator(".budget button").count() == 63
        page.goto((here / "clock.html").as_uri())
        page.get_by_role("button", name="Timestamps", exact=True).click()
        assert "625.00 ms" in page.locator("#details").inner_text()
        page.keyboard.press("b")
        assert "625.00 ms" not in page.locator("#details").inner_text()
        page.goto((here / "image.html").as_uri())
        assert "220" in page.locator("#stats").inner_text()


def test_risk_and_tiles(page):
    from pathlib import Path

    here = Path(__file__).resolve().parents[1] / "examples"
    report = here / "demo.html"
    from diditsee import Report

    reference = Report.load(report)
    page.goto(report.as_uri())
    page.get_by_role("button", name="Miss risk", exact=True).click()
    for seconds in (0.1, 0.25, 0.5, 1.0):
        page.get_by_role("button", name=f"{int(seconds * 1000)} ms", exact=True).click()
        cells = page.locator("#details table .probability code").all_text_contents()
        for i, value in enumerate(cells):
            assert float(value.strip("<%")) == pytest.approx(
                100 * reference.risk(seconds, i)["miss_rate"], abs=0.011
            )
    page.locator("#details table button").first.click()
    assert page.locator("#clock").text_content() != "4.000s"
    page.goto((here / "tiles.html").as_uri())
    assert page.locator(".viewButton").count() == 13
    assert "Global" in page.locator("#rightTag").inner_text()
    before = page.locator("#right").get_attribute("src")
    page.locator(".viewButton").first.click()
    assert page.locator("#right").get_attribute("src") != before
    assert "Tile" in page.locator("#rightTag").inner_text()
    page.keyboard.press("b")
    assert page.locator(".viewButton").count() == 3
    assert "Global" in page.locator("#rightTag").inner_text()
    page.goto((here / "collisions.html").as_uri())
    assert "Timestamp collision" in page.locator("#warnings").inner_text()


def test_probe_details(page):
    from pathlib import Path

    report = Path(__file__).resolve().parents[1] / "examples" / "probes" / "internvl.html"
    page.goto(report.as_uri())
    assert "99.05%" in page.locator("#details").inner_text()
    assert "4.83%" in page.locator("#details").inner_text()
    assert "4.36 bits" in page.locator("#details").inner_text()
    assert "448" in page.locator("#warnings").inner_text()
    page.locator(".outcomes button").last.click()
    assert "red" in page.locator("#answer").inner_text()
    assert "Gray control" in page.locator("#warnings").inner_text()
    page.keyboard.press("a")
    assert "orange" in page.locator("#answer").inner_text()
    page.set_viewport_size({"width": 375, "height": 830})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("button", name="Timestamps", exact=True).click()
    assert "No time in seconds" in page.locator("#details").inner_text()


def test_gallery(page):
    from pathlib import Path

    from diditsee.catalog import MEDIA_MODELS as MODELS

    root = Path(__file__).resolve().parents[1] / "examples"
    page.goto((root / "index.html").as_uri())
    assert page.locator("a.card").count() == len(MODELS)
    assert page.locator("img").evaluate("im=>im.naturalWidth") > 0
    for alias in MODELS:
        page.locator(f'a[href="probes/{alias}.html"]').click()
        assert page.locator(".outcomes button").count() == 2
        assert page.locator("#details table").is_visible()
        assert page.locator("#right").evaluate("im=>im.naturalWidth") > 0
        page.go_back()
    page.set_viewport_size({"width": 360, "height": 720})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_order_and_context(page):
    from pathlib import Path

    examples = Path(__file__).resolve().parents[1] / "examples"
    page.goto((examples / "order.html").as_uri())
    assert "Same token IDs" in page.locator("h1").inner_text()
    assert page.locator("pre").first.inner_text() == "HOLD"
    page.get_by_role("button", name="Run B").click()
    assert page.locator("pre").first.inner_text() == "CLEARED"
    page.locator(".pics button").first.click()
    assert page.locator("dialog img").evaluate("im=>im.naturalWidth") > 0
    page.get_by_role("button", name="Close preview").click()
    page.goto((examples / "budget.html").as_uri())
    page.get_by_label("Find exact text").fill("6811: HOLD")
    assert page.locator("mark").count() == 1
    page.get_by_role("button", name="Kept").click()
    assert page.locator("mark").count() == 0
    page.get_by_role("button", name="Token IDs").click()
    assert page.locator("pre").inner_text().split()[0].isdigit()
    page.set_viewport_size({"width": 360, "height": 740})
    for name in ["budget", "tools", "labels", "order"]:
        page.goto((examples / (name + ".html")).as_uri())
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name


def test_label_filter(page):
    from pathlib import Path

    ex = Path(__file__).resolve().parents[1] / "examples"
    page.goto((ex / "labels.html").as_uri())
    assert page.locator("section").count() == 4
    page.get_by_label("Filter examples").select_option("no_usable_targets")
    assert page.locator("section").count() == 1
    assert "Line 2" in page.locator("section").inner_text()
