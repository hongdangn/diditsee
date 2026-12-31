"""Compare actual post-template IDs, tensors and explicit evidence requirements."""

from __future__ import annotations

import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .catalog import TRACE_MODELS, resolve
from .generation import prepare
from .loaders import encode, load_processor
from .media import thumb
from .requests import read_request
from .training import _ints

SCHEMA = "diditsee/context/1"


def _fingerprint(value):
    if hasattr(value, "detach"):
        import torch

        a = value.detach().cpu().contiguous()
        dtype = str(a.dtype).removeprefix("torch.")
        data = a.reshape(-1).view(torch.uint8).numpy()
        shape = list(a.shape)
    else:
        a = np.asarray(value)
        if a.dtype.kind not in "buif":
            raise ValueError("Use dense numeric tensors for capture")
        dtype = str(a.dtype)
        data = np.ascontiguousarray(a).view(np.uint8)
        shape = list(a.shape)
    return dict(dtype=dtype, shape=shape, sha256=hashlib.sha256(data).hexdigest())


def _item(label, im):
    return dict(
        name=label,
        width=im.width,
        height=im.height,
        sha256=hashlib.sha256(im.tobytes()).hexdigest(),
        preview=thumb(im, 500),
    )


def _intervals(ids, slot):
    result = []
    if slot is None:
        return result
    for i, x in enumerate(ids):
        if x != slot:
            continue
        if not result or result[-1][1] != i:
            result.append([i, i])
        result[-1][1] += 1
    return result


def capture_inputs(
    batch,
    *,
    tokenizer=None,
    model="captured",
    revision=None,
    image_token_id=None,
    context=None,
    reserve=0,
    truncate="right",
    require=(),
):
    """Capture one sequence from a model input mapping. All other dense tensors are hashed.

    context and reserve model a hypothetical slicing policy. Never mutate the batch.
    Without a tokenizer we still compare token IDs, but cannot check string anchors.
    """
    seq = batch["input_ids"]
    if hasattr(seq, "tolist"):
        seq = seq.tolist()
    if len(seq) == 1 and isinstance(seq[0], (list, tuple)):
        seq = seq[0]
    ids = _ints(seq, "input_ids")
    if min(ids) < 0:
        raise ValueError("Expected non-negative token IDs")
    if truncate not in ("right", "left") or type(reserve) is not int or reserve < 0:
        raise ValueError("Invalid truncation or reserve")
    if context is None:
        if reserve:
            raise ValueError("A reserve requires a context length")
        size = len(ids)
    elif type(context) is not int or context <= reserve:
        raise ValueError("The context must be larger than the reserved token count")
    else:
        size = context - reserve
    n = len(ids)
    start = max(0, n - size) if truncate == "left" else 0
    end = min(n, start + size)

    def decode(x):
        return tokenizer.decode(x, skip_special_tokens=False) if tokenizer is not None else ""

    text = decode(ids)
    kept = text if n <= size else decode(ids[start:end])
    anchors = []
    if isinstance(require, str):
        require = [require]
    for term in require:
        if not isinstance(term, str) or not term or tokenizer is None:
            raise ValueError("Provide nonempty text anchors and a tokenizer")
        state = "absent" if term not in text else "kept" if term in kept else "cut"
        anchors.append(dict(text=term, status=state))
    spans = _intervals(ids, image_token_id)
    visual = sum(b - a for a, b in spans)
    lost = visual - sum(max(0, min(end, b) - max(start, a)) for a, b in spans)
    inputs = {k: _fingerprint(v) for k, v in batch.items() if k != "input_ids" and v is not None}
    issues = []
    if size < n:
        issues.append("over_budget")
    if lost:
        issues.append("visual_tokens_removed")
    if any(a < start < b or a < end < b for a, b in spans):
        issues.append("split_visual_block")
    if any(a["status"] != "kept" for a in anchors):
        issues.append("missing_anchor")
    return dict(
        schema=SCHEMA,
        model=model,
        revision=revision,
        ids=ids,
        prompt_sha256=hashlib.sha256(np.asarray(ids, dtype="<i8")).hexdigest(),
        text=text,
        kept=kept,
        context=context,
        reserve=reserve,
        truncate=truncate,
        length=n,
        window=[start, end],
        visual=visual,
        lost=lost,
        spans=spans,
        anchors=anchors,
        tensors=inputs,
        issues=issues,
        media=[],
        roles=[],
        tools=[],
    )


def trace_request(
    path,
    *,
    model,
    revision=None,
    offline=False,
    trust_remote_code=False,
    processor=None,
    question="Compare the supplied evidence.",
    pages=None,
    add_generation_prompt=True,
    generate=False,
    device="cpu",
    max_tokens=64,
    **kwargs,
):
    """Run a local request through the native chat encoder, optionally loading weights for generation."""
    messages, tools, media = read_request(path, question=question, pages=pages)
    name, rev = resolve(str(model), revision)
    text_only = any(v.repo == name and v.media == "text" for v in TRACE_MODELS.values())
    if text_only and media:
        raise ValueError("This alias supports text traces only")
    p = (
        processor
        if processor is not None
        else load_processor(name, rev, offline, trust_remote_code, text_only=text_only)
    )
    tok = getattr(p, "tokenizer", p)
    if tok is p:
        if media:
            raise ValueError("This tokenizer cannot process images")
        for m in messages:
            if isinstance(m["content"], list):
                m["content"] = "".join(t["text"] for t in m["content"])
    else:
        for m in messages:
            if isinstance(m["content"], str) and m["content"]:
                m["content"] = [{"type": "text", "text": m["content"]}]
    batch = encode(p, messages, tools, add_generation_prompt=add_generation_prompt)
    slot = getattr(p, "image_token_id", None)
    record = capture_inputs(
        batch,
        tokenizer=tok,
        model=Path(name).name if Path(name).is_dir() else name,
        revision=rev,
        image_token_id=slot,
        **kwargs,
    )
    record.update(
        roles=[m["role"] for m in messages],
        media=[_item(*item) for item in media],
        processor=type(p).__name__,
        transformers=version("transformers"),
        generation_prompt=add_generation_prompt,
    )
    if media and "pixel_values" not in batch:
        record["issues"].append("missing_pixel_values")
    if media and slot is not None and not record["visual"]:
        record["issues"].append("missing_image_tokens")
    if not media and record["visual"]:
        record["issues"].append("unbound_image_tokens")
    if len({(i["width"], i["height"], i["sha256"]) for i in record["media"]}) < len(media):
        record["issues"].append("duplicate_image")
    if tools:
        # A name may occur in an old assistant message even when a template
        # ignores tool declarations. Compare the two encodings directly.
        try:
            without = encode(p, messages, None, add_generation_prompt=add_generation_prompt)
            plain = without["input_ids"][0].tolist()
        except (ValueError, TypeError, KeyError, RuntimeError):
            record["tool_effect"] = "unavailable"
        else:
            record["tool_effect"] = "changed" if plain != record["ids"] else "unchanged"
            record["tool_delta"] = record["length"] - len(plain)
            if record["tool_effect"] == "unchanged":
                record["issues"].append("tool_declarations_no_effect")
    for t in tools or []:
        label = t["function"]["name"]
        record["tools"].append(
            dict(name=label, present=label in record["text"], kept=label in record["kept"])
        )
    if any(not x["kept"] for x in record["tools"]):
        record["issues"].append("tool_name_missing")
    if generate:
        if not 1 <= max_tokens <= 4096:
            raise ValueError("Choose 1–4096 generated tokens")
        if record["context"] is not None and record["length"] + max_tokens > record["context"]:
            if "over_budget" not in record["issues"]:
                record["issues"].append("generation_over_budget")
        elif "over_budget" not in record["issues"]:
            import torch
            from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

            cls = AutoModelForCausalLM if tok is p else AutoModelForImageTextToText
            net = (
                cls.from_pretrained(
                    name,
                    revision=rev,
                    trust_remote_code=False,
                    local_files_only=offline,
                    dtype="auto",
                )
                .to(device)
                .eval()
            )
            with torch.inference_mode():
                result = net.generate(
                    **prepare(batch, net, device, record),
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    num_beams=1,
                )
            start = 1 if net.config.is_encoder_decoder else record["length"]
            output = result[0, start:].tolist()
            record["answer"] = tok.decode(output, skip_special_tokens=True).strip()
            record["generated_ids"] = output
    return record


def diff_inputs(a, b):
    """First ID mismatch and exact tensor drift, independent of model outputs."""
    if a.get("schema") != SCHEMA or b.get("schema") != SCHEMA:
        raise ValueError("Expected context traces")
    prefix = 0
    for x, y in zip(a["ids"], b["ids"], strict=False):
        if x != y:
            break
        prefix += 1
    names = a["tensors"].keys() | b["tensors"].keys()
    changed = sorted(k for k in names if a["tensors"].get(k) != b["tensors"].get(k))

    def images(run):
        return [(m["width"], m["height"], m["sha256"]) for m in run["media"]]

    x, y = images(a), images(b)
    same = a["ids"] == b["ids"]
    return dict(
        prefix=prefix,
        same_ids=same,
        first=None if same else prefix,
        tensors=changed,
        media_order=x != y and sorted(x) == sorted(y),
        source_changed=x != y,
        same_inputs=same and not changed,
        same_model=(a["model"], a["revision"]) == (b["model"], b["revision"]),
    )
