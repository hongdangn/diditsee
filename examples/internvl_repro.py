"""Exercise InternVL's unmodified video processor, then its 448 px alternative.

The reproduction is pinned to the InternVL3.5-1B-HF alias and Transformers 5.5.4.
It uses one model loaded once and the same red frames for both calls.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from diditsee import MODELS


def main():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    ref = MODELS["internvl"]
    path = str(args.checkpoint or ref.repo)
    kwargs = dict(local_files_only=bool(args.checkpoint), trust_remote_code=False)
    if not args.checkpoint:
        kwargs["revision"] = ref.revision
    p = AutoProcessor.from_pretrained(path, **kwargs)
    model = (
        AutoModelForImageTextToText.from_pretrained(path, dtype="auto", **kwargs)
        .to(args.device)
        .eval()
    )
    pixels = np.zeros((3, 128, 256, 3), dtype=np.uint8)
    pixels[..., 0] = 255
    content = [
        {"type": "video"},
        {"type": "text", "text": "What color is this? Answer with one word."},
    ]
    text = p.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    for size in (None, 448):
        options = {} if size is None else {"size": {"height": size, "width": size}}
        batch = p(
            text=[text], videos=[pixels], do_sample_frames=False, return_tensors="pt", **options
        )
        print("Processor output", tuple(batch.pixel_values.shape))
        try:
            with torch.inference_mode():
                ids = model.generate(**batch.to(args.device), do_sample=False, max_new_tokens=8)
        except RuntimeError as exc:
            if size is not None or "shape" not in str(exc) or "invalid" not in str(exc):
                raise
            print("Unmodified processor raised", str(exc))
            continue
        answer = p.tokenizer.decode(ids[0, batch.input_ids.shape[1] :], skip_special_tokens=True)
        print("Answer", repr(answer))
        if size and "red" not in answer.lower():
            raise RuntimeError("Unexpected result for the aligned video")


if __name__ == "__main__":
    main()
