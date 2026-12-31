"""Reproduce the request-level experiments with native processors and optional inference."""

import argparse
import json
from pathlib import Path

from diditsee import context_report, diff_inputs, save_diagnostic, trace_request
from diditsee.catalog import TRACE_MODELS
from diditsee.loaders import load_processor

ROOT = Path(__file__).resolve().parent / "inputs"
PDF_QUESTION = "What is the disposition of the first shipment?"
ANSWER_QUESTION = PDF_QUESTION + " Answer HOLD or CLEARED only."


def measure(alias, *, local=None, trust=False, generate=False):
    """A single row in the published table. No generation unless requested."""
    spec = TRACE_MODELS[alias]
    name = str(Path(local) / alias) if local else spec.repo
    allow = alias == "qwen4" and trust
    p = load_processor(name, spec.revision, bool(local), allow, text_only=spec.media == "text")
    opts = dict(model=name, revision=spec.revision, offline=bool(local), processor=p)
    agent = trace_request(ROOT / "agent.json", **opts)
    text = trace_request(ROOT / "question.txt", **opts)
    row = dict(
        model=spec.repo,
        revision=spec.revision,
        transformers=agent["transformers"],
        processor=agent["processor"],
        agent_ids=agent["length"],
        tool_delta=agent.get("tool_delta"),
        tool_effect=agent["tool_effect"],
        agent_issues=agent["issues"],
        text_ids=text["length"],
    )
    pair = []
    if spec.media != "text":
        pair = [
            trace_request(
                ROOT / "shipments.pdf",
                question=ANSWER_QUESTION if generate else PDF_QUESTION,
                pages=order,
                generate=generate,
                max_tokens=56,
                **opts,
            )
            for order in ([1, 2], [2, 1])
        ]
        d = diff_inputs(*pair)
        row.update(
            pdf_ids=pair[0]["length"],
            image_slots=pair[0]["visual"],
            same_ids=d["same_ids"],
            changed_tensors=d["tensors"],
            prompt_hashes=[r["prompt_sha256"] for r in pair],
            pixel_hashes=[r["tensors"]["pixel_values"]["sha256"] for r in pair],
        )
    return row, pair


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aliases", nargs="+", choices=TRACE_MODELS)
    parser.add_argument("--local", type=Path, help="Folder of local snapshots named by alias")
    parser.add_argument(
        "--trust-remote-code", action="store_true", help="Only for reviewed Qwen4 processor files"
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Load weights and use the longer, explicit answer prompt",
    )
    parser.add_argument("-o", type=Path, default=Path("study"))
    args = parser.parse_args()
    args.o.mkdir(parents=True, exist_ok=False)
    rows = {}
    for key in args.aliases:
        rows[key], runs = measure(
            key, local=args.local, trust=args.trust_remote_code, generate=args.generate
        )
        if runs:
            save_diagnostic(context_report(*runs), args.o / (key + ".html"))
        print(key, json.dumps(rows[key]))
        (args.o / "matrix.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
