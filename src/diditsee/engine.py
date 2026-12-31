"""One processor per experiment. Model weights are loaded only for generation."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from . import dense, qwen, vision
from .catalog import family
from .generation import generate
from .loaders import encode, load_processor
from .media import Source
from .qwen import metadata


def capture(processor, src, indices, ids, batch, edge):
    key = family(processor)
    if key in vision.IMAGE_ONLY:
        if src.video:
            raise ValueError("Use a still image with this processor")
        out, views = vision.still(key, processor, batch, ids, edge)
    elif key == "qwen":
        out, views = qwen._tensors(processor, src, indices, ids, batch, edge)
    else:
        out, views = dense.tensors(key, processor, src, indices, ids, batch, edge)
    out["family"] = key
    if (
        key == "internvl"
        and src.video
        and out["processed_size"] == [384, 384]
        and processor.image_seq_length == 256
    ):
        out["layout_warning"] = (
            "This captured 384 × 384 layout may fail in the InternVL3.5-1B-HF "
            "vision tower. Verify the patch grid before generation."
        )
    if src.video:
        stamps = {(g["timestamp"], g["pts"]) for g in out["groups"] if g["timestamp"] is not None}
        out["time_collisions"] = len(stamps) - len({t for t, _ in stamps})
    return out, views


def prompt_for(processor, kind, question):
    key = family(processor)
    if key == "florence":
        if kind != "image":
            raise ValueError("Florence-2 supports still images only")
        if question == "Describe what happens.":
            return "<CAPTION>"
        if question not in {"<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>", "<OCR>"}:
            raise ValueError(
                "For Florence use <CAPTION>, <DETAILED_CAPTION>, <MORE_DETAILED_CAPTION> or <OCR>"
            )
        return question
    if key == "qwen":
        return qwen.format_prompt(processor, kind, question)
    forbidden = ("<image>", "<video>", "<IMG_CONTEXT>", "<|", "<placeholder>", "<end_of_utterance>")
    if any(x in question for x in forbidden):
        raise ValueError("Avoid reserved token delimiters in questions")
    content = [{"type": kind}, {"type": "text", "text": question}]
    options = {}
    if key == "smolvlm2":
        options["processor_kwargs"] = {"fps": processor.video_processor.fps}
    return processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        **options,
    )


class Engine:
    """One processor, and optionally one generator, reused across interventions."""

    def __init__(self, model, backend, revision, offline, trust_remote_code=False):
        from .catalog import TRACE_MODELS

        if any(m.repo == str(model) and m.media == "text" for m in TRACE_MODELS.values()):
            raise ValueError("Use diditsee trace with text model aliases")
        self.model_id = str(model)
        self.revision = revision
        self.offline = offline
        self.backend = backend
        self.generator = None
        self.mm = None
        self.p = load_processor(self.model_id, revision, offline, trust_remote_code)
        self.family = family(self.p)
        self.original = None
        self.versions = {n: version(n) for n in ("transformers", "torch", "torchvision")}
        if backend == "vllm":
            if self.family != "qwen":
                raise ValueError(
                    "The vLLM adapter supports Qwen only. Use Transformers for this model."
                )
            if offline and not Path(self.model_id).is_dir():
                raise ValueError(
                    "For offline vLLM use a local model directory and HF_HUB_OFFLINE=1"
                )
            try:
                from vllm.config import ModelConfig
                from vllm.multimodal import MULTIMODAL_REGISTRY
            except ImportError as exc:
                raise RuntimeError(
                    "vLLM backend requires a compatible vLLM 0.36.0 environment"
                ) from exc
            self.versions["vllm"] = version("vllm")
            cfg = ModelConfig(model=self.model_id, revision=revision, trust_remote_code=False)
            self.mm = MULTIMODAL_REGISTRY.create_processor(cfg)

    def sample(self, src: Source, n):
        if self.family in vision.IMAGE_ONLY:
            raise ValueError("Use a still image with this processor")
        if self.family == "florence":
            raise ValueError("Florence-2 supports still images only")
        if n is None and self.family != "qwen":
            n = min(8, len(src.times))
        return [int(x) for x in self.p.video_processor.sample_frames(metadata(src), num_frames=n)]

    def _vllm(self, src, indices, raw, prompt):
        # vLLM 0.36.0's multimodal registry consumes predecoded arrays with metadata.
        if src.video:
            info = dict(
                total_num_frames=len(src.times),
                duration=src.info["duration"],
                frames_indices=list(indices),
                fps=src.info["fps"],
                video_backend="pyav",
                do_sample_frames=False,
            )
            data = {"video": [(raw, info)]}
        else:
            data = {"image": raw}
        items = self.mm.info.parse_mm_data(data)
        result = self.mm(prompt, items)
        return list(result["prompt_token_ids"]), result["mm_kwargs"].get_data()

    def trace(
        self,
        src,
        indices,
        frames,
        question,
        edge,
        mode,
        generate_answer,
        device,
        max_tokens,
        probe=False,
        max_prompt_tokens=None,
    ):
        p = self.p
        native = self.family in vision.IMAGE_ONLY
        if native and src.video:
            raise ValueError("Use a still image with this processor")
        if not native:
            prompt = prompt_for(p, src.info["kind"], question)
        control = mode == "blind"
        if control:
            blank = Image.new("RGB", frames[indices[0]].size, (128, 128, 128))
            frames = dict.fromkeys(indices, blank)
        note = None
        if src.video:
            raw = np.stack([np.asarray(frames[i]) for i in indices])
            meta = metadata(src, indices)
            if mode == "timestamps":
                if self.family != "qwen":
                    raise ValueError("Timestamp correction currently requires a Qwen processor")
                meta.frames_indices = [round(src.times[i] * 1_000_000) for i in indices]
                meta.fps = 1_000_000
            videos = [[raw]] if self.family == "smolvlm2" else [raw]
            kwargs = dict(videos=videos, video_metadata=[meta], do_sample_frames=False)
            if self.family == "internvl":
                # This checkpoint uses a 32 x 32 patch lattice before 2x pixel shuffle.
                # A 384px video frame would yield an odd 27 x 27 lattice.
                img = p.image_processor.size
                size = p.video_processor.size
                if (
                    size["height"],
                    size["width"],
                    img["height"],
                    img["width"],
                    p.image_seq_length,
                ) == (384, 384, 448, 448, 256):
                    kwargs["size"] = dict(height=img["height"], width=img["width"])
                    note = (
                        f"InternVL video resize adjusted from {size['width']} × {size['height']} "
                        f"to {img['width']} × {img['height']} to match the image tower. "
                        "Video normalization is unchanged."
                    )
        else:
            raw = frames[0]
            kwargs = dict(images=[raw])
        if self.mm is not None:
            ids, batch = self._vllm(src, indices, raw, prompt)
        elif native:
            messages = [
                dict(
                    role="user",
                    content=[{"type": "image", "image": raw}, {"type": "text", "text": question}],
                )
            ]
            batch = encode(p, messages)
            ids = batch["input_ids"][0].tolist()
        else:
            batch = p(text=[prompt], return_tensors="pt", **kwargs)
            ids = batch["input_ids"][0].tolist()
        detail, pics = capture(p, src, indices, ids, batch, edge)
        detail["versions"] = self.versions
        if note:
            if detail["processed_size"] != [img["width"], img["height"]]:
                raise ValueError("InternVL processor did not apply the requested video dimensions")
            detail["adjustment"] = note
        if self.family == "qwen":
            detail["clock"] = (
                "pts intervention"
                if mode == "timestamps"
                else ("index / fps" if src.video else None)
            )
        if self.family == "florence":
            detail["question"] = prompt
        if max_prompt_tokens is not None:
            detail["prompt_limit"] = max_prompt_tokens
            if detail["prompt_tokens"] > max_prompt_tokens:
                detail["over_budget"] = True
                return detail, pics
        if generate_answer:
            generate(self, batch, detail, device, max_tokens, probe=probe, control=control)
        return detail, pics
