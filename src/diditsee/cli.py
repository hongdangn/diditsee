"""Command line interface for the local debugger."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

import av

from . import MODELS, Event, __version__, compare, inspect_media
from .demo import FLASH, QUESTION, make_demo
from .diagnostics import add_commands, run_diagnostic
from .media import digest


def parse_event(s):
    try:
        fields = s.split(":", 2)
        return Event(float(fields[0]), float(fields[1]), fields[2] if len(fields) > 2 else "")
    except (ValueError, IndexError) as exc:
        raise argparse.ArgumentTypeError(
            "Use START:END[:LABEL] in seconds, e.g. 3.875:4.125:Flash"
        ) from exc


def common(p):
    p.add_argument(
        "--max-prompt-tokens",
        type=int,
        help="Fail if a prompt is over budget. Skip generation for that run.",
    )
    p.add_argument(
        "--window-ms", type=float, help="Estimate uniform-start miss risk for this event duration"
    )
    p.add_argument(
        "--max-miss-rate",
        type=float,
        help="Fail if run A exceeds this probability (0 to 1, default window 250 ms)",
    )
    p.add_argument("--open", action="store_true", help="Open the HTML report in your browser")
    p.add_argument("--force", action="store_true", help="Replace existing output files")
    p.add_argument("--fail-on-miss", action="store_true", help="Exit 2 if run A misses any event")
    p.add_argument(
        "--max-drift-ms",
        type=int,
        help="Fail if any video run has missing timestamps or exceeds this drift",
    )


def model_args(p):
    p.add_argument(
        "--backend",
        choices=["preview", "transformers", "vllm"],
        default=None,
        help="Default is preview. Supplying --model selects Transformers.",
    )
    p.add_argument("--model", help="Alias from diditsee models, Hub ID, or local directory")
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow pinned Qwen4 or reviewed local processor code",
    )
    p.add_argument("--revision", help="Hub revision for remote checkpoints")
    p.add_argument(
        "--offline", action="store_true", help="Load local or cached Transformers files only"
    )
    p.add_argument(
        "--generate", action="store_true", help="Also generate a greedy answer with Transformers"
    )
    p.add_argument("--device", default="cpu", help="PyTorch device for generation")
    p.add_argument("--max-tokens", type=int, default=64, help="Limit generated tokens per run")
    p.add_argument("--max-edge", type=int, help="Resize before processing, preserving aspect ratio")


def parser():
    p = argparse.ArgumentParser(
        prog="diditsee",
        description="Debug LLM and VLM inputs, training labels and media preprocessing.",
    )
    p.add_argument("-V", "--version", action="version", version=f"diditsee {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    add_commands(sub)
    sub.add_parser("models", help="Show pinned checkpoint aliases and media support")
    d = sub.add_parser("demo", help="Create the local mountain cable car demo and replay")
    d.add_argument(
        "-o", "--output", type=Path, default=Path("diditsee-demo"), help="New demo directory"
    )
    model_args(d)
    common(d)
    inspect = sub.add_parser("inspect", help="Trace a local video or image")
    inspect.add_argument("file", type=Path)
    inspect.add_argument(
        "--indices",
        type=Path,
        help="JSON list of zero-based frame indices from an external sampler",
    )
    inspect.add_argument("--events", type=Path, help="Load an events.json saved in the browser")
    inspect.add_argument("--frames", type=int, help="Requested sampling slots, maximum 768")
    inspect.add_argument(
        "--sampling", choices=["uniform", "native"], help="PTS grid or native Qwen sampler"
    )
    inspect.add_argument("--question", default="Describe what happens.")
    inspect.add_argument(
        "--event",
        type=parse_event,
        action="append",
        default=[],
        metavar="START:END[:LABEL]",
        help="Half-open interval in seconds. Repeat for multiple events",
    )
    inspect.add_argument(
        "--replay",
        choices=["cover", "timestamps", "blind"],
        help="Replay with evidence, corrected time or gray pixels (blind requires --generate)",
    )
    inspect.add_argument(
        "--preview-limit",
        type=int,
        default=240,
        help="Source thumbnails before adding selected frames",
    )
    inspect.add_argument(
        "--thumb-edge", type=int, default=640, help="Maximum edge in report thumbnails"
    )
    model_args(inspect)
    pair = sub.add_parser("compare", help="Compare two HTML reports or pixel-free JSON traces")
    pair.add_argument("a", type=Path)
    pair.add_argument("b", type=Path)
    pair.add_argument(
        "--precision",
        choices=["exact", "bf16", "normalized-bf16"],
        default="exact",
        help="Visual tensor comparison precision for --fail-on-change",
    )
    pair.add_argument("--run-a", type=int, default=0, choices=[0, 1])
    pair.add_argument("--run-b", type=int, default=0, choices=[0, 1])
    pair.add_argument(
        "--fail-on-change",
        action="store_true",
        help="Fail on selected index, tensor or token sequence differences",
    )
    for cmd in [pair, inspect]:
        cmd.add_argument(
            "-o",
            "--output",
            default=Path("comparison.html" if cmd is pair else "report.html"),
            type=Path,
        )
        cmd.add_argument("--json", type=Path, help="Write a pixel-free trace as well")
        common(cmd)
    return p


def _outputs(args):
    if args.cmd == "demo":
        out = args.output / "report.html"
        trace = args.output / "trace.json"
        inputs = []
    else:
        out, trace = args.output, args.json
        inputs = [args.file] if args.cmd == "inspect" else [args.a, args.b]
    if getattr(args, "indices", None):
        inputs.append(args.indices)
    if getattr(args, "events", None):
        inputs.append(args.events)
    if out.suffix.lower() != ".html" or (trace and trace.suffix.lower() != ".json"):
        raise ValueError("Use .html for --output and .json for --json")
    for dest in (out, trace):
        if dest is None:
            continue
        if dest.resolve() in {i.resolve() for i in inputs}:
            raise ValueError("Cannot overwrite an input")
        if dest.exists() and not args.force:
            raise FileExistsError(f"{dest} already exists. Choose another output or use --force")
    return out, trace


def _run(args):
    if args.cmd in ("trace", "audit", "diff"):
        return run_diagnostic(args)
    if args.cmd == "models":
        print("Alias       Media          Checkpoint (Transformers)")
        for key, spec in MODELS.items():
            print(f"{key:11} {spec.media:14} {spec.repo} @ {spec.revision[:10]}")
        print(
            "trace supports text aliases and text + image aliases. inspect supports images or video as listed."
        )
        print("vLLM preprocessing is supported for qwen and qwen3vl only.")
        return 0
    if args.cmd in {"inspect", "demo"} and args.backend is None:
        args.backend = "transformers" if args.model or args.generate else "preview"
    out, trace = _outputs(args)
    if args.max_prompt_tokens is not None and args.max_prompt_tokens < 1:
        raise ValueError("Set a positive prompt budget")
    if args.max_drift_ms is not None and args.max_drift_ms < 0:
        raise ValueError("Drift threshold must be non-negative")
    if args.cmd == "compare":
        report = compare(args.a, args.b, args.run_a, args.run_b)
    else:
        kwargs = {
            k: getattr(args, k)
            for k in (
                "model",
                "backend",
                "revision",
                "offline",
                "trust_remote_code",
                "generate",
                "device",
                "max_tokens",
                "max_prompt_tokens",
                "max_edge",
            )
        }
        if args.cmd == "demo":
            path = make_demo(args.output, force=args.force)
            report = inspect_media(
                path, frames=8, evidence=[FLASH], question=QUESTION, replay="cover", **kwargs
            )
        else:
            plan = None
            if args.indices:
                plan = json.loads(args.indices.read_text(encoding="utf-8"))
                if not isinstance(plan, list):
                    raise ValueError("--indices expects a JSON list of ordered integer indices")
            if args.events:
                saved = json.loads(args.events.read_text(encoding="utf-8"))
                if not isinstance(saved, dict) or saved.get("schema") != "diditsee/events/1":
                    raise ValueError("Use the events.json exported by Event lab")
                if saved["sha256"] != digest(args.file):
                    raise ValueError("Event file belongs to different media")
                args.event.extend(Event(**entry) for entry in saved["events"])
            report = inspect_media(
                args.file,
                evidence=args.event,
                question=args.question,
                frames=args.frames,
                frame_indices=plan,
                sampling=args.sampling,
                replay=args.replay,
                preview_limit=args.preview_limit,
                thumb_edge=args.thumb_edge,
                **kwargs,
            )
    if args.fail_on_miss and not report.runs[0]["events"]:
        raise ValueError("--fail-on-miss requires evidence for run A")
    if args.max_drift_ms is not None and any(r["backend"] == "preview" for r in report.runs):
        raise ValueError("Timestamp checks require a model backend")
    if args.max_drift_ms is not None and report.source["kind"] != "video":
        raise ValueError("Timestamp checks require video")
    if args.max_prompt_tokens is not None and any("prompt_tokens" not in r for r in report.runs):
        raise ValueError("Prompt budgets require model traces")
    risks = []
    if args.max_miss_rate is not None and not 0 <= args.max_miss_rate <= 1:
        raise ValueError("--max-miss-rate must be a probability from 0 to 1")
    if args.window_ms is not None or args.max_miss_rate is not None:
        duration = (250 if args.window_ms is None else args.window_ms) / 1000
        risks = [report.risk(duration, i) for i in range(len(report.runs))]
    report.save(out)
    if trace:
        report.save(trace)
    failures = []
    for i, r in enumerate(report.runs):
        label = "AB"[i]
        print(
            f"{label}  {r['backend']} / {r['mode']}  ·  {r['selected']} selected, {r['skipped']} skipped",
            end="",
        )
        if r["events"]:
            print(f"  ·  {r['covered']}/{len(r['events'])} events", end="")
        if "tokens" in r:
            print(f"  ·  {r['tokens']} visual tokens", end="")
        print()
        if args.max_prompt_tokens is not None and r["prompt_tokens"] > args.max_prompt_tokens:
            failures.append(
                f"{label} has {r['prompt_tokens']} prompt tokens, limit {args.max_prompt_tokens}"
            )
        if risks:
            risk = risks[i]
            print(
                f"   {risk['window'] * 1000:g} ms window  {risk['miss_rate']:.2%} uniform-start miss risk, longest gap {risk['largest_gap']:.3f}s"
            )
            if (
                i == 0
                and args.max_miss_rate is not None
                and risk["miss_rate"] > args.max_miss_rate + 1e-12
            ):
                failures.append("A exceeds the allowed miss rate")
        if r.get("adjustment"):
            print("   " + r["adjustment"])
        if r.get("requested_frames") and r["requested_frames"] != r["selected"]:
            print(f"   Requested {r['requested_frames']} frames, sampler returned {r['selected']}.")
        if r.get("time_collisions"):
            print(
                f"   {r['time_collisions']} distinct reference times share earlier timestamp labels."
            )
        if "answer" in r:
            print("   Answer  " + json.dumps(r["answer"]))
        if i == 0 and args.fail_on_miss and r["coverage"] != 1:
            failures.append("A missed an event")
        if args.max_drift_ms is not None and (
            r.get("max_error") is None or r["max_error"] * 1000 > args.max_drift_ms + 1e-6
        ):
            failures.append(f"{label} has missing or drifting timestamps")
    if len(report.runs) == 2:
        diff = report.data["diff"]
        print(f"Frame overlap: {diff['jaccard']:.1%}")
        if report.data.get("probe"):
            print(
                "Gray control  " + ("same decoded answer" if diff["answer"] else "answer changed")
            )
        if getattr(args, "fail_on_change", False):
            tensor_key = {
                "exact": "tensor_sha256",
                "bf16": "bf16_sha256",
                "normalized-bf16": "normalized_bf16_sha256",
            }[args.precision]
            if args.precision == "normalized-bf16" and diff[tensor_key] is None:
                raise ValueError("Both traces need Qwen normalized fingerprints from v0.3 or newer")
            for prop in ("grid", "tensor_shape", "auxiliary_sha256"):
                if diff[prop] is False:
                    failures.append(f"Changed: {prop}")
            for key in ("same_order", tensor_key, "prompt_sha256"):
                if diff[key] is False or (
                    key != "same_order"
                    and (report.runs[0].get(key) is None) != (report.runs[1].get(key) is None)
                ):
                    failures.append(f"Changed: {key}")
    print(f"HTML  {out}")
    if trace:
        print(f"JSON  {trace}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    for failure in failures:
        print(f"FAIL  {failure}", file=sys.stderr)
    return 2 if failures else 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return _run(args)
    except (
        ValueError,
        RuntimeError,
        OSError,
        ImportError,
        av.FFmpegError,
        TypeError,
        KeyError,
        IndexError,
    ) as exc:
        print(f"diditsee: {exc}", file=sys.stderr)
        return 1
