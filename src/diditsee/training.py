"""Causal-LM supervision checks on the tensors returned by a collator."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral


def _ints(values, name, *, mask=False):
    if hasattr(values, "tolist"):
        values = values.tolist()
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{name} must be a nonempty 1D integer sequence")
    if any(not isinstance(i, Integral) or (not mask and isinstance(i, bool)) for i in values):
        raise ValueError(f"Expected integer values for {name}")
    if mask and any(i not in (0, 1) for i in values):
        raise ValueError(f"{name} must be binary")
    return list(map(int, values))


def audit_row(row, *, ignore_index=-100, visual_ids=(), include_positions=False):
    """Check one unshifted decoder-only example. Position zero has no prediction.

    Supply an optional 'expected_mask' for exact target positions, e.g. a trusted
    assistant-only mask. No role boundary is inferred from chat delimiters.
    """
    if not isinstance(row, Mapping) or not {"input_ids", "labels"} <= row.keys():
        raise ValueError("Each row needs input_ids and labels")
    ids = _ints(row["input_ids"], "input_ids")
    n = len(ids)
    labels = _ints(row["labels"], "labels")
    active = _ints(row.get("attention_mask", [1] * n), "attention_mask", mask=True)
    expected = None
    if "expected_mask" in row:
        expected = _ints(row["expected_mask"], "expected_mask", mask=True)
    if not (len(labels) == len(active) == n and (expected is None or len(expected) == n)):
        raise ValueError("IDs, labels and masks must have equal lengths")
    if min(ids) < 0 or any(y < 0 and y != ignore_index for y in labels):
        raise ValueError("Only the ignore index may be negative")
    visual = set(visual_ids)
    errors = {}
    flagged = False
    states = []

    def issue(reason, i):
        nonlocal flagged
        flagged = True
        item = errors.setdefault(reason, {"count": 0, "first": i})
        item["count"] += 1

    count = 0
    for i, (tok, y) in enumerate(zip(ids, labels, strict=True)):
        flagged = False
        labeled = y != ignore_index
        context = bool(i and active[i - 1] and active[i])
        if labeled:
            if not active[i]:
                issue("labeled_padding", i)
            elif i and not active[i - 1]:
                issue("target_after_padding", i)
            if y != tok:
                issue("label_id_mismatch", i)
            if tok in visual:
                issue("labeled_visual_token", i)
            count += int(context)
        if expected is not None and i and active[i]:
            if labeled and not expected[i]:
                issue("unexpected_target", i)
            if not labeled and expected[i]:
                issue("missing_target", i)
        if include_positions:
            states.append(
                "error"
                if flagged
                else "pad"
                if not active[i]
                else "target"
                if labeled and context
                else "ignored"
            )
    if not count:
        issue("no_usable_targets", 0)
    result = dict(length=n, attended=sum(active), targets=count, issues=errors)
    if include_positions:
        result.update(ids=ids, labels=labels, states=states)
    return result


def audit_batch(batch, **kwargs):
    """Check a batched collator mapping with shape [batch, time], without mutation."""
    fields = {
        name: batch[name]
        for name in ("input_ids", "labels", "attention_mask", "expected_mask")
        if name in batch
    }
    if not {"input_ids", "labels"} <= fields.keys():
        raise ValueError("Batch must contain input_ids and labels")
    n = len(fields["input_ids"])
    if n == 0 or any(len(v) != n for v in fields.values()):
        raise ValueError("Expected matching, nonempty batch dimensions")
    return [audit_row({k: v[i] for k, v in fields.items()}, **kwargs) for i in range(n)]
