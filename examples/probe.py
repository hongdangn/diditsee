"""Run one original/gray pair. Prints the measured answer and comparable token decisions."""

from __future__ import annotations

import argparse
from pathlib import Path

from diditsee import inspect_media
from diditsee.catalog import MEDIA_MODELS as MODELS

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias", choices=MODELS)
    parser.add_argument("--checkpoint", type=Path, help="Local snapshot of the named alias")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("probes"))
    args = parser.parse_args()
    image = args.alias == "florence"
    path = HERE / ("beacon.png" if image else "summit.mp4")
    options = {} if image else dict(frames=3, evidence=[(3.875, 4.125, "Beacon flashes")])
    question = "<CAPTION>" if image else "What color is the cable car? Answer in one word."
    report = inspect_media(
        path,
        backend="transformers",
        model=str(args.checkpoint or args.alias),
        offline=bool(args.checkpoint),
        question=question,
        generate=True,
        replay="blind",
        device=args.device,
        max_tokens=24 if image else 10,
        max_edge=384,
        thumb_edge=384,
        preview_limit=24,
        **options,
    )
    a, b = report.runs
    print(args.alias, a["indices"], a["tokens"], repr(a["answer"]), repr(b["answer"]))
    for row in report.data["probe"]["decisions"]:
        print(row["step"], repr(row["token"]), repr(row["alternative"]), round(row["bits"], 3))
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    report.save(folder / f"{args.alias}.html")
    report.save(folder / f"{args.alias}.json")


if __name__ == "__main__":
    main()
