"""Offline HTML reports, pixel-free JSON exports, and paired comparisons."""

from __future__ import annotations

import json
import tempfile
import webbrowser
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

SCHEMA = "diditsee/1"
START = '<script id="trace" type="application/json">'
END = "</script>"


def _dump(obj, pretty=False):
    return json.dumps(
        obj,
        ensure_ascii=False,
        allow_nan=False,
        indent=2 if pretty else None,
        separators=None if pretty else (",", ":"),
    )


def _write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf-8"
    ) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
        except Exception:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def difference(a, b):
    left, right = set(a["indices"]), set(b["indices"])
    return dict(
        only_a=sorted(left - right),
        only_b=sorted(right - left),
        jaccard=len(left & right) / len(left | right),
        same_order=a["indices"] == b["indices"],
        same_evidence=[(e["start"], e["end"]) for e in a["events"]]
        == [(e["start"], e["end"]) for e in b["events"]],
        **{
            k: (a.get(k) == b.get(k) if a.get(k) is not None and b.get(k) is not None else None)
            for k in [
                "tensor_sha256",
                "bf16_sha256",
                "normalized_bf16_sha256",
                "prompt_sha256",
                "grid",
                "answer",
                "tensor_shape",
                "auxiliary_sha256",
            ]
        },
    )


@dataclass
class Report:
    data: dict
    assets: dict

    def __post_init__(self):
        if (
            not isinstance(self.data, dict)
            or self.data.get("schema") != SCHEMA
            or not 1 <= len(self.runs) <= 2
        ):
            raise ValueError("Expected a DidItSee v1 report with one or two runs")
        if not isinstance(self.assets, dict) or not self.source["times"]:
            raise ValueError("Invalid report media")
        n = len(self.source["times"])
        for run in self.runs:
            indices = run["indices"]
            if (
                not indices
                or indices != sorted(indices)
                or any(type(i) is not int or i < 0 or i >= n for i in indices)
            ):
                raise ValueError("Invalid source frame references")
            if run["selected"] != len(indices):
                raise ValueError("Inconsistent sample count")
        if len(self.runs) == 2:
            self.data["diff"] = difference(*self.runs)

    @property
    def runs(self):
        return self.data["runs"]

    @property
    def source(self):
        return self.data["source"]

    def risk(self, window=0.25, run=0):
        """Uniform-start miss risk for an event lasting window seconds."""
        from .sampling import miss_risk

        if self.source["kind"] != "video" or not 0 <= run < len(self.runs):
            raise ValueError("Select a video run to measure sampling risk")
        return miss_risk(
            self.source["duration"],
            (self.source["times"][j] for j in self.runs[run]["indices"]),
            window,
        )

    def to_json(self):
        return _dump(self.data, True) + "\n"

    def html(self):
        root = files("diditsee").joinpath("web")

        def read(name):
            return root.joinpath(name).read_text(encoding="utf-8")

        # The payload is inert JSON. Never interpolate labels or filenames into markup.
        payload = _dump(dict(trace=self.data, assets=self.assets)).replace("<", "\\u003c")
        return (
            read("index.html")
            .replace("/*STYLE*/", read("style.css"))
            .replace("/*SCRIPT*/", read("app.js"))
            .replace("<!--DATA-->", START + payload + END)
        )

    def save(self, path):
        dest = Path(path)
        if dest.suffix.lower() not in {".html", ".json"}:
            raise ValueError("Output must end in .html or .json")
        return _write(dest, self.to_json() if dest.suffix.lower() == ".json" else self.html())

    def show(self, path="diditsee.html"):
        out = self.save(path).resolve()
        webbrowser.open(out.as_uri())
        return out

    @classmethod
    def load(cls, path):
        content = Path(path).read_text(encoding="utf-8")
        if content.lstrip().startswith("{"):
            return cls(json.loads(content), {})
        if START not in content:
            raise ValueError("Supply a DidItSee .html report or .json trace")
        payload = json.loads(content.split(START, 1)[1].split(END, 1)[0])
        return cls(payload["trace"], payload["assets"])


def compare(a, b, run_a=0, run_b=0):
    """Join two reports for the exact same media stream."""
    a = a if isinstance(a, Report) else Report.load(a)
    b = b if isinstance(b, Report) else Report.load(b)
    if a.source["sha256"] != b.source["sha256"] or a.source["times"] != b.source["times"]:
        raise ValueError("Comparison requires identical source bytes and frame timestamps")
    if not (0 <= run_a < len(a.runs) and 0 <= run_b < len(b.runs)):
        raise ValueError("Requested run does not exist")
    source = {**a.assets.get("source", {}), **b.assets.get("source", {})}
    outputs = [r.assets.get("processed", [[], []])[i] for r, i in [(a, run_a), (b, run_b)]]
    return Report(
        dict(schema=SCHEMA, source=a.source, runs=[a.runs[run_a], b.runs[run_b]]),
        dict(source=source, processed=outputs),
    )
