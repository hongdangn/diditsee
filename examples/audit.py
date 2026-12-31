"""Stream dataset-level counts to CSV. Each input row is one video and its events."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from diditsee import sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", type=Path, nargs="?", default=Path(__file__).with_name("events.jsonl")
    )
    parser.add_argument("--budgets", type=int, nargs="+", default=[3, 4, 7, 8, 12, 16, 32, 64])
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["video", "budget", "unique_frames", "events", "hits", "coverage"])
    with args.manifest.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                path = args.manifest.parent / obj["file"]
                for r in sweep(path, obj["events"], args.budgets):
                    writer.writerow(
                        [
                            obj["file"],
                            r["selected"],
                            r["unique"],
                            len(r["events"]),
                            r["covered"],
                            r["coverage"],
                        ]
                    )
            except (ValueError, KeyError, TypeError, OSError) as error:
                parser.error(f"Line {i}: {error}")


if __name__ == "__main__":
    main()
