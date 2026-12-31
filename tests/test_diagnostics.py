import math

import numpy as np
import pytest

from diditsee import MODELS, compare, inspect_media
from diditsee.catalog import family, resolve
from diditsee.cli import main
from diditsee.generation import decisions
from diditsee.sampling import miss_risk


def test_registry(capsys):
    assert main(["models"]) == 0
    out = capsys.readouterr().out
    for name, spec in MODELS.items():
        assert name in out and spec.repo in out and len(spec.revision) == 40
        assert resolve(name, None) == (spec.repo, spec.revision)
        assert resolve(name, "tag") == (spec.repo, "tag")
    with pytest.raises(ValueError, match="Unsupported processor"):
        family(object())


def test_risk_exact():
    # A single sample at 0.5 covers starts in (0.25, 0.5] on a domain of length 0.75.
    r = miss_risk(1, [0, 0.5, 0.5], 0.25)
    assert r["miss_rate"] == pytest.approx(2 / 3)
    assert r["largest_gap"] == 0.5
    assert miss_risk(1, [0], 1)["miss_rate"] == 0
    assert miss_risk(1, [1], 1)["miss_rate"] == 1
    assert miss_risk(1, [], 0.2)["miss_rate"] == 1
    assert miss_risk(1, [0.25, 0.5, 0.75], 0.25)["miss_rate"] == 0


def test_risk_against_exhaustive_start_grid():
    rng = np.random.default_rng(142)
    for _ in range(40):
        times = np.round(rng.random(8), 2)
        w = float(rng.uniform(0.01, 0.9))
        starts = np.linspace(0, 1 - w, 20001)
        hit = np.any((times[:, None] >= starts) & (times[:, None] < starts + w), axis=0)
        assert miss_risk(1, times, w)["miss_rate"] == pytest.approx(1 - hit.mean(), abs=0.0005)


@pytest.mark.parametrize("w", [-1, 0, 2, math.inf, math.nan])
def test_risk_invalid(w):
    with pytest.raises(ValueError):
        miss_risk(1, [0.5], w)


def test_risk_check(clip, still, tmp_path, capsys):
    dest = tmp_path / "risk.html"
    args = ["inspect", str(clip), "--frames", "2", "--window-ms", "100", "-o", str(dest)]
    assert main([*args, "--max-miss-rate", "0.5"]) == 2
    assert dest.is_file()
    assert "90.91%" in capsys.readouterr().out
    assert main([*args, "--force", "--max-miss-rate", "1"]) == 0
    assert main([*args, "--force", "--max-miss-rate", "nan"]) == 1
    with pytest.raises(ValueError):
        inspect_media(still).risk()
    base = inspect_media(clip)
    with pytest.raises(ValueError):
        base.risk(run=1)
    with pytest.raises(ValueError, match="Blind replay"):
        inspect_media(still, replay="blind")


def test_decisions_compare_shared_histories_only():
    def row(i, ref, p, forced=False):
        return dict(id=i, reference_id=ref, text=str(i), reference_logp=math.log(p), forced=forced)

    a = [row(0, 0, 1, True), row(1, 1, 0.75), row(2, 2, 0.8), row(3, 3, 0.75)]
    b = [row(0, 0, 1, True), row(1, 1, 0.75), row(5, 2, 0.1), row(4, 3, 0.1)]
    d = decisions(a, b)
    assert [x["step"] for x in d] == [2, 3]
    assert d[0]["bits"] == 0
    assert d[1]["bits"] == pytest.approx(3)
    assert d[1]["diverged"]
    with pytest.raises(ValueError, match="reference token"):
        decisions([a[1]], [b[0]])


def test_compare_drops_pair_specific_diagnostics(still):
    a = inspect_media(still)
    a.data["probe"] = {"decisions": []}
    assert "probe" not in compare(a, a).data


def test_budget_on_existing_reports(tmp_path):
    from pathlib import Path

    f = Path(__file__).resolve().parents[1] / "examples" / "transformers.json"
    dest = tmp_path / "pair.html"
    args = ["compare", str(f), str(f), "-o", str(dest), "--max-prompt-tokens"]
    assert main([*args, "4"]) == 2
    assert main([*args, "4096", "--force"]) == 0


def test_scalar_prompt_limit_rejected_on_preview(clip):
    with pytest.raises(ValueError, match="Prompt budgets"):
        inspect_media(clip, max_prompt_tokens=8)


def test_imported_indices(clip, tmp_path):
    from diditsee import Report

    source = tmp_path / "indices.json"
    source.write_text("[0,1,1,11]", encoding="utf-8")
    path = tmp_path / "import.html"
    args = [
        "inspect",
        str(clip),
        "--indices",
        str(source),
        "-o",
        str(path),
        "--force",
        "--event",
        "0.3:0.4",
        "--replay",
        "cover",
    ]
    assert main(args) == 0
    r = Report.load(path)
    assert r.runs[0]["mode"] == "provided" and r.runs[0]["indices"] == [0, 1, 1, 11]
    assert r.runs[0]["repeats"] == 1 and r.runs[1]["coverage"] == 1
    assert main([*args, "--frames", "4"]) == 1
    for invalid in ("[10,1]", "[]", "[12]", "[1.0]", "[true]", '{"indices":[1]}'):
        source.write_text(invalid, encoding="utf-8")
        assert main(args) == 1
    assert main([*args, "--json", str(source)]) == 1


def test_custom_plan_boundaries(clip, still):
    with pytest.raises(ValueError, match="frame_indices"):
        inspect_media(clip, frame_indices=range(769))
    with pytest.raises(ValueError, match="frame_indices"):
        inspect_media(still, frame_indices=[0])
    report = inspect_media(clip, frame_indices=np.array([0, 4, 4, 11]))
    assert report.runs[0]["skipped"] == 9
