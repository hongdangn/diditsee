"""Public inspection API."""

from __future__ import annotations

import platform
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path

from .catalog import family, resolve
from .media import MAX_SLOTS, Source, thumb
from .report import SCHEMA, Report
from .sampling import Event, cover, metrics, normalize, uniform


def _validate_indices(values, size):
    from operator import index

    try:
        indices = []
        for item in values:
            if isinstance(item, bool) or len(indices) >= MAX_SLOTS:
                raise ValueError("Invalid ordered frame_indices or too many slots")
            indices.append(index(item))
    except TypeError as exc:
        raise ValueError("Expected integer frame_indices") from exc
    if not indices or indices != sorted(indices) or indices[0] < 0 or indices[-1] >= size:
        raise ValueError("Invalid ordered frame_indices")
    return indices


def inspect_media(
    path: str | Path,
    *,
    backend: str = "preview",
    model: str | None = None,
    revision: str | None = None,
    offline: bool = False,
    trust_remote_code: bool = False,
    frames: int | None = None,
    frame_indices: Iterable[int] | None = None,
    sampling: str | None = None,
    evidence: Iterable[Event | tuple] = (),
    replay: str | None = None,
    question: str = "Describe what happens.",
    generate: bool = False,
    device: str = "cpu",
    max_tokens: int = 64,
    max_prompt_tokens: int | None = None,
    max_edge: int | None = None,
    preview_limit: int = 240,
    thumb_edge: int = 640,
) -> Report:
    """Inspect one local image or video. No model or network is used with preview."""
    if max_prompt_tokens is not None and (
        backend == "preview" or type(max_prompt_tokens) is not int or max_prompt_tokens < 1
    ):
        raise ValueError("Prompt budgets require a model backend and a positive integer")
    if backend not in ("preview", "transformers", "vllm"):
        raise ValueError("Backend must be preview, transformers or vllm")
    if backend == "preview" and (model or revision):
        raise ValueError("Specify --backend transformers or vllm to use a model")
    if generate and backend != "transformers":
        raise ValueError("Answer generation requires --backend transformers")
    if not 1 <= max_tokens <= 4096 or not question.strip():
        raise ValueError("Provide a question and between 1 and 4096 new tokens")
    if frames is not None and (type(frames) is not int or not 1 <= frames <= MAX_SLOTS):
        raise ValueError(f"Frame count must be between 1 and {MAX_SLOTS}")
    if not 2 <= preview_limit <= 2000 or not 64 <= thumb_edge <= 2048:
        raise ValueError("Use 2–2000 preview frames and thumbnail edge 64–2048")
    if max_edge is not None and not 32 <= max_edge <= 8192:
        raise ValueError("max_edge must be between 32 and 8192")
    if replay not in (None, "cover", "timestamps", "blind"):
        raise ValueError("Replay must be cover, timestamps or blind")
    if replay == "blind" and not generate:
        raise ValueError("Blind replay requires --backend transformers --generate")
    if replay == "timestamps" and backend != "transformers":
        raise ValueError("Timestamp intervention requires Transformers")
    src = Source.load(path)
    evidence = list(evidence)
    if not src.video and (
        evidence or replay in ("cover", "timestamps") or sampling or frames is not None
    ):
        raise ValueError("Sampling, events and temporal replay apply to videos only")
    events = normalize(evidence, src.info["duration"])
    if replay == "cover" and not events:
        raise ValueError("Evidence replay needs --event START:END")
    if frame_indices is not None:
        if not src.video or frames is not None or sampling is not None:
            raise ValueError("Supply frame_indices on video without frames or sampling")
        provided = _validate_indices(frame_indices, len(src.times))
    engine = None
    if backend != "preview":
        from .engine import Engine

        model, revision = resolve(model or "qwen", revision)
        engine = Engine(model, backend, revision, offline, trust_remote_code)
    mode = sampling or ("native" if engine else "uniform")
    if not src.video:
        mode = "image"
        indices = [0]
    elif frame_indices is not None:
        mode = "provided"
        indices = provided
    elif mode == "uniform":
        indices = uniform(src.times, frames or min(8, len(src.times)))
    elif mode == "native" and engine:
        indices = engine.sample(src, frames)
    else:
        raise ValueError("Use uniform sampling or choose a model backend for native sampling")
    if not 1 <= len(indices) <= MAX_SLOTS or min(indices) < 0 or max(indices) >= len(src.times):
        raise ValueError(
            "Processor produced an invalid or oversized sample. Set --frames explicitly"
        )
    plans = [(mode, indices)]
    if replay:
        plans.append((replay, cover(src.times, indices, events) if replay == "cover" else indices))
    needed = set(i for _, plan in plans for i in plan)
    # Bound decoded RGB storage. Resize optional pre-processor inputs before retaining them.
    w, h = src.info["width"], src.info["height"]
    area = w * h * min(1, (max_edge or max(w, h)) / max(w, h)) ** 2
    if max(len(needed), len(indices)) * area > 160_000_000:
        raise ValueError("Large decoded batch. Reduce --frames or set --max-edge (changes input)")
    pictures, previews = src.read(needed, events, thumb_edge, preview_limit, max_edge)
    runs = []
    processed = []
    for name, plan in plans:
        run = dict(
            backend=backend,
            model=Path(model).name if model and Path(model).is_dir() else model,
            revision=revision,
            question=question,
            mode=name,
            base=mode,
            indices=plan,
            max_edge=max_edge,
            input_size=list(pictures[plan[0]].size),
            requested_frames=frames,
            runtime={
                "python": platform.python_version(),
                **{n: version(n) for n in ("av", "numpy", "Pillow")},
            },
            **metrics(src.times, plan, events),
        )
        if engine:
            detail, views = engine.trace(
                src,
                plan,
                pictures,
                question,
                thumb_edge,
                name,
                generate,
                device,
                max_tokens,
                probe=replay == "blind",
                max_prompt_tokens=max_prompt_tokens,
            )
            run.update(detail)
        else:
            views = [thumb(pictures[i], thumb_edge) for i in plan] if max_edge else []
        if name == "blind":
            for key in (
                "indices",
                "prompt_sha256",
                "tensor_shape",
                "grid",
                "auxiliary_sha256",
                "tokens",
                "dtype",
            ):
                if runs[0].get(key) != run.get(key):
                    raise ValueError(
                        f"Blind replay changed {key}. Refusing an uncontrolled comparison."
                    )
            run["control"] = "RGB(128,128,128) before processing"
        runs.append(run)
        processed.append(views)
    data = dict(schema=SCHEMA, source=src.info, runs=runs)
    if replay == "blind" and not runs[1].get("over_budget"):
        data["probe"] = dict(decisions=runs[1].pop("decisions"), step_limit=128)
    return Report(data, dict(source=previews, processed=processed))


def inspect_video(video: str | Path, **kwargs) -> Report:
    result = inspect_media(video, **kwargs)
    if result.source["kind"] != "video":
        raise ValueError("Expected video input")
    return result


def inspect_image(image: str | Path, **kwargs) -> Report:
    result = inspect_media(image, **kwargs)
    if result.source["kind"] != "image":
        raise ValueError("Expected image input")
    return result


def inspect_batch(
    path: str | Path,
    batch,
    processor,
    *,
    frame_indices: Iterable[int] | None = None,
    evidence: Iterable[Event | tuple] = (),
    question: str = "See the captured prompt below.",
    preview_limit: int = 240,
    thumb_edge: int = 640,
) -> Report:
    """Trace a single unbatched visual item from an existing PyTorch BatchFeature.

    For video, pass original ordered frame indices before temporal padding. The
    caller owns this mapping. The supplied prompt and tensors are never recomputed.
    """
    from .engine import capture

    key = family(processor)
    if not 2 <= preview_limit <= 2000 or not 64 <= thumb_edge <= 2048:
        raise ValueError("Invalid preview limits")
    src = Source.load(path)
    evidence = list(evidence)
    if src.video:
        if frame_indices is None:
            raise ValueError("Video requires original frame_indices before padding")
        indices = _validate_indices(frame_indices, len(src.times))
    else:
        if frame_indices is not None or evidence:
            raise ValueError("Frame indices and evidence apply to video only")
        indices = [0]
    events = normalize(evidence, src.info["duration"])
    kind = src.info["kind"]
    if (
        batch["input_ids"].ndim != 2
        or batch["input_ids"].shape[0] != 1
        or ("image_grid_thw" in batch and "video_grid_thw" in batch)
        or (key == "qwen" and kind + "_grid_thw" not in batch)
    ):
        raise ValueError("Expected one prompt and one matching image or video")
    ids = batch["input_ids"][0].detach().cpu().tolist()
    detail, processed = capture(processor, src, indices, ids, batch, thumb_edge)
    detail.setdefault("clock", "captured")
    _, views = src.read(set(), events, thumb_edge, preview_limit, also_preview=indices)
    run = dict(
        backend="transformers",
        mode="captured",
        model=type(processor).__name__,
        revision=None,
        question=question,
        indices=indices,
        input_size=[src.info["width"], src.info["height"]],
        runtime={
            "python": platform.python_version(),
            **{n: version(n) for n in ("av", "numpy", "Pillow")},
        },
        versions={n: version(n) for n in ("transformers", "torch")},
        **metrics(src.times, indices, events),
        **detail,
    )
    return Report(
        dict(schema=SCHEMA, source=src.info, runs=[run]), dict(source=views, processed=[processed])
    )
