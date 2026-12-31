"""Greedy generation and paired decision logging without retaining full vocabulary scores."""

from __future__ import annotations

import math

MAX_STEPS = 128


class DecisionLog:
    """Observe greedy steps through the first split, inclusive. Never mutate scores."""

    def __init__(self, tokenizer, baseline=None):
        self.tokenizer = tokenizer
        self.baseline = baseline
        self.rows = []
        self.split = False

    def __call__(self, input_ids, scores):
        step = len(self.rows)
        if (
            self.split
            or step >= MAX_STEPS
            or (self.baseline is not None and step >= len(self.baseline))
        ):
            return scores
        if scores.shape[0] != 1:
            raise ValueError("Decision logging requires a single greedy sequence")
        logp = scores[0].detach().float().log_softmax(-1)
        chosen = int(logp.argmax())
        ref = chosen if self.baseline is None else self.baseline[step]["id"]
        lp = float(logp[ref])
        if not math.isfinite(float(logp[chosen])):
            raise ValueError("The model returned invalid next-token scores")
        self.rows.append(
            dict(
                id=chosen,
                text=self.tokenizer.decode([chosen], skip_special_tokens=False),
                reference_id=ref,
                reference_logp=lp if math.isfinite(lp) else None,
                forced=int(logp.isfinite().sum()) == 1,
            )
        )
        self.split = ref != chosen
        return scores


def decisions(a, b):
    """Pair only comparable histories. Log ratio is measured in bits for the A token."""
    rows = []
    for step, (left, right) in enumerate(zip(a, b, strict=False)):
        if left["id"] != right["reference_id"]:
            raise ValueError("The recorded reference token does not match the original")
        x, y = left["reference_logp"], right["reference_logp"]
        if not left["forced"] and not right["forced"] and x is not None and y is not None:
            rows.append(
                dict(
                    step=step + 1,
                    token=left["text"],
                    alternative=right["text"],
                    original=math.exp(x),
                    control=math.exp(y),
                    bits=(x - y) / math.log(2),
                    diverged=left["id"] != right["id"],
                )
            )
        if left["id"] != right["id"]:
            break
    return rows


def prepare(batch, model, device, detail):
    # LFM3-VL's projection expects floating inputs in the checkpoint dtype.
    # Keep hashes of the processor output, record any cast separately.
    if getattr(model.config, "model_type", None) == "lfm3_vl" and "pixel_values" in batch:
        pixels = batch["pixel_values"]
        if pixels.dtype != model.dtype:
            detail["pixel_cast"] = f"{pixels.dtype} → {model.dtype}"
            batch["pixel_values"] = pixels.to(model.dtype)
    return batch.to(device)


def generate(engine, batch, detail, device, max_tokens, *, probe=False, control=False):
    import torch
    from transformers import AutoModelForImageTextToText

    if engine.generator is None:
        engine.generator = (
            AutoModelForImageTextToText.from_pretrained(
                engine.model_id,
                revision=engine.revision,
                dtype="auto",
                trust_remote_code=False,
                local_files_only=engine.offline,
            )
            .to(device)
            .eval()
        )
    model = engine.generator
    opts = dict(max_new_tokens=max_tokens, do_sample=False, num_beams=1)
    if model.config.is_encoder_decoder:
        opts["early_stopping"] = False
    detail["generation"] = dict(device=str(device), **opts)
    if probe:
        tap = DecisionLog(engine.p.tokenizer, engine.original if control else None)
        opts["logits_processor"] = [tap]
    with torch.inference_mode():
        result = model.generate(**prepare(batch, model, device, detail), **opts)
    start = 1 if model.config.is_encoder_decoder else detail["prompt_tokens"]
    ids = result[0, start:].tolist()
    detail["answer"] = engine.p.tokenizer.decode(ids, skip_special_tokens=True).strip()
    if probe:
        if [r["id"] for r in tap.rows] != ids[: len(tap.rows)]:
            raise ValueError("The decoder did not use the observed greedy scores")
        if control:
            detail["decisions"] = decisions(engine.original, tap.rows)
        else:
            engine.original = tap.rows
