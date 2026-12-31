"""File interfaces for context and training checks."""

from __future__ import annotations

import json
import webbrowser
from collections import Counter
from importlib.resources import files
from pathlib import Path

from .context import SCHEMA, diff_inputs, trace_request
from .report import _dump, _write
from .training import audit_row


def training_data(path, *, limit=100, visual_ids=(), ignore_index=-100):
    """Read every nonblank line. Retain bounded details with flagged rows first."""
    if not 1 <= limit <= 1000:
        raise ValueError("Choose 1–1000 detail rows")
    counts = Counter()
    clean = []
    flagged = []
    n = bad = targets = attended = 0
    with Path(path).open(encoding="utf8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                opts = dict(visual_ids=visual_ids, ignore_index=ignore_index)
                row = audit_row(raw, **opts)
            except ValueError as e:
                raise ValueError(f"Line {i} — {e}") from e
            n += 1
            targets += row["targets"]
            attended += row["attended"]
            bad += int(bool(row["issues"]))
            counts.update(row["issues"].keys())
            bucket = flagged if row["issues"] else clean
            if len(bucket) < limit:
                detail = audit_row(raw, include_positions=True, **opts)
                for key in ("states", "ids", "labels"):
                    detail[key] = detail[key][:512]
                bucket.append(dict(line=i, **detail))
    if not n:
        raise ValueError("Empty training file")
    return dict(
        schema="diditsee/training/1",
        rows=n,
        failed=bad,
        targets=targets,
        attended=attended,
        counts=dict(counts),
        examples=(flagged + clean)[:limit],
    )


def save_diagnostic(data, path):
    """Write standalone HTML or JSON. Context JSON omits thumbnails but contains text and IDs."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        payload = json.loads(_dump(data))
        for record in payload.get("runs", []):
            for item in record["media"]:
                item.pop("preview", None)
        _write(path, _dump(payload, pretty=True))
    elif path.suffix.lower() == ".html":
        view = files("diditsee").joinpath("web", "diagnostics.html").read_text(encoding="utf8")
        _write(path, view.replace("__DIDITSEE_DATA__", _dump(data).replace("<", "\\u003c")))
    else:
        raise ValueError("Use an HTML or JSON file")
    return path


def context_report(*runs):
    if len(runs) not in (1, 2) or any(r.get("schema") != SCHEMA for r in runs):
        raise ValueError("Supply one or two context traces")
    return dict(
        schema="diditsee/comparison/1",
        runs=list(runs),
        diff=diff_inputs(*runs) if len(runs) == 2 else None,
    )


def add_commands(sub):
    t = sub.add_parser("trace", help="Inspect an agent conversation, text, PDF or ordered images")
    t.add_argument("file", type=Path)
    t.add_argument("--model", required=True)
    t.add_argument("--offline", action="store_true")
    t.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow pinned Qwen4 or reviewed local processor code",
    )
    t.add_argument("--revision")
    t.add_argument(
        "--question", default="Compare the supplied evidence.", help="Question for image/PDF inputs"
    )
    t.add_argument("--pages", help="One-based PDF pages, e.g. 1,3,2")
    g = t.add_mutually_exclusive_group()
    g.add_argument("--against", type=Path, help="Second request with the same processor")
    g.add_argument("--against-pages", help="Alternative order or subset in the same PDF")
    t.add_argument("--no-generation-prompt", action="store_true", help="Omit the generation suffix")
    t.add_argument("--context", type=int, help="Simulate a context budget without altering inputs")
    t.add_argument("--reserve", type=int, default=0, help="Keep this many slots for the answer")
    t.add_argument(
        "--truncate",
        choices=["left", "right"],
        default="right",
        help="Side to discard during simulation",
    )
    t.add_argument(
        "--require",
        action="append",
        default=[],
        help="Require a case-sensitive substring in decoded IDs",
    )
    t.add_argument(
        "--generate", action="store_true", help="Load local weights for greedy generation"
    )
    t.add_argument("--max-tokens", type=int, default=64)
    t.add_argument("--device", default="cpu")
    d = sub.add_parser("diff", help="Compare two saved context JSON traces without model downloads")
    d.add_argument("a", type=Path)
    d.add_argument("b", type=Path)
    a = sub.add_parser("audit", help="Check post-collation training labels in JSONL")
    a.add_argument("file", type=Path)
    a.add_argument(
        "--limit", type=int, default=100, help="Show up to this many examples. Check all rows."
    )
    a.add_argument(
        "--visual-id",
        type=int,
        action="append",
        default=[],
        help="Flag labels on an image placeholder. Repeatable.",
    )
    a.add_argument("--ignore-index", type=int, default=-100)
    for parser, name in [(t, "context"), (a, "training"), (d, "diff")]:
        parser.add_argument("-o", "--output", type=Path, default=Path(name + ".html"))
        parser.add_argument(
            "--json", type=Path, help="Also save JSON with potentially sensitive inputs"
        )
        parser.add_argument("--open", action="store_true")
        parser.add_argument("--force", action="store_true")
        parser.add_argument("--check", action="store_true", help="Exit 2 on any issue")
        if parser != a:
            parser.add_argument(
                "--fail-on-change", action="store_true", help="Exit 2 for changed IDs or tensors"
            )


def _pages(pages):
    return [int(v) for v in pages.split(",")] if pages is not None else None


def _saved(path):
    doc = json.loads(path.read_text("utf8"))
    if not isinstance(doc, dict):
        raise ValueError("Expected a context JSON")
    if doc.get("schema") == SCHEMA:
        return doc
    if doc.get("schema") != "diditsee/comparison/1" or len(doc["runs"]) != 1:
        raise ValueError("Use single-run JSON from trace")
    return doc["runs"][0]


def run_diagnostic(args):
    sources = [getattr(args, name, None) for name in ("file", "against", "a", "b")]
    for path, suffix in [(args.output, ".html"), (args.json, ".json")]:
        if not path:
            continue
        if path.suffix.lower() != suffix:
            raise ValueError(f"Expected {suffix} output")
        if any(p and path.resolve() == p.resolve() for p in sources):
            raise ValueError("Cannot overwrite an input")
        if path.exists() and not args.force:
            raise FileExistsError(f"{path} exists. Use --force to overwrite")
    fail = False
    if args.cmd == "audit":
        data = training_data(
            args.file, limit=args.limit, visual_ids=args.visual_id, ignore_index=args.ignore_index
        )
        print(f"{data['failed']}/{data['rows']} rows flagged · {data['targets']} targets")
        for name, n in data["counts"].items():
            print(name, n)
        fail = args.check and bool(data["failed"])
    else:
        if args.cmd == "diff":
            runs = [_saved(args.a), _saved(args.b)]
        else:
            if args.fail_on_change and not (args.against or args.against_pages):
                raise ValueError("--fail-on-change needs a comparison")
            opts = dict(
                model=args.model,
                revision=args.revision,
                offline=args.offline,
                trust_remote_code=args.trust_remote_code,
                require=args.require,
                question=args.question,
                context=args.context,
                reserve=args.reserve,
                truncate=args.truncate,
                generate=args.generate,
                device=args.device,
                max_tokens=args.max_tokens,
                add_generation_prompt=not args.no_generation_prompt,
            )
            runs = [trace_request(args.file, pages=_pages(args.pages), **opts)]
            if args.against or args.against_pages:
                runs.append(
                    trace_request(
                        args.against or args.file,
                        pages=_pages(args.against_pages or args.pages),
                        **opts,
                    )
                )
        data = context_report(*runs)
        for i, r in enumerate(runs):
            print(
                f"{'AB'[i]}  {r['length']} IDs · {r['visual']} image placeholders · {', '.join(r['issues']) or 'no flags'}"
            )
            if "answer" in r:
                print("Answer", json.dumps(r["answer"]))
            fail |= bool(args.check and r["issues"])
        diff = data["diff"]
        if diff:
            print(
                "Common prefix",
                diff["prefix"],
                "· Changed tensors",
                ", ".join(diff["tensors"]) or "none",
            )
            if diff["media_order"]:
                print("Same images, different order")
            fail |= args.fail_on_change and not diff["same_inputs"]
    for path in (args.output, args.json):
        if path:
            print(save_diagnostic(data, path))
    if args.open:
        webbrowser.open(args.output.resolve().as_uri())
    return 2 if fail else 0
