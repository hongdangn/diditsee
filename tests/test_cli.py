import json
import subprocess
import sys

from diditsee import Report
from diditsee.cli import main


def test_cli_roundtrip(clip, tmp_path):
    out = tmp_path / "view.html"
    data = tmp_path / "view.json"
    command = [
        "inspect",
        str(clip),
        "--frames",
        "2",
        "--event",
        "0.3:0.4:flash",
        "--replay",
        "cover",
        "-o",
        str(out),
        "--json",
        str(data),
    ]
    assert main(command + ["--fail-on-miss"]) == 2
    assert out.exists() and json.loads(data.read_text(encoding="utf-8"))["runs"][1]["coverage"] == 1
    assert main(command) == 1
    assert main(command + ["--force"]) == 0
    args = ["compare", str(out), str(out), "-o", str(tmp_path / "both.html"), "--fail-on-change"]
    assert main(args) == 0
    assert main(args + ["--force", "--run-b", "1"]) == 2


def test_errors(tmp_path, still):
    dest = tmp_path / "r.html"
    assert main(["inspect", "absent.mp4", "-o", str(dest)]) == 1
    assert main(["inspect", str(still), "--fail-on-miss", "-o", str(dest)]) == 1
    assert not dest.exists()
    assert main(["inspect", str(still), "--max-drift-ms", "50", "-o", str(dest)]) == 1
    dest.write_text("keep", encoding="utf-8")
    assert main(["inspect", str(dest), "-o", str(dest), "--force"]) == 1
    assert dest.read_text(encoding="utf-8") == "keep"
    assert main(["compare", str(dest), str(dest), "-o", str(tmp_path / "compare.html")]) == 1


def test_bad_args():
    import pytest

    with pytest.raises(SystemExit) as ex:
        main(["inspect", "something", "--event", "broken"])
    assert ex.value.code == 2


def test_module():
    p = subprocess.run(
        [sys.executable, "-m", "diditsee", "--version"], capture_output=True, check=True, text=True
    )
    assert "diditsee" in p.stdout


def test_demo(tmp_path):
    assert main(["demo", "-o", str(tmp_path)]) == 0
    a = Report.load(tmp_path / "report.html")
    assert a.source["width"] == 640 and len(a.source["times"]) == 192
    assert a.runs[0]["coverage"] == 0 and a.runs[1]["coverage"] == 1
    assert a.runs[1]["events"][0]["hits"] == [98]
    assert (tmp_path / "beacon.png").exists()
    assert main(["demo", "-o", str(tmp_path)]) == 1
