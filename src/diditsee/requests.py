"""Turn explicit local files into an ordered multimodal request."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageOps

MAX_IMAGES = 16
MAX_PIXELS = 32_000_000


def render_pages(path, pages=None):
    try:
        import pypdfium2 as pdf
    except ImportError as e:
        raise RuntimeError('Install the pdf extra with pip install ".[pdf]"') from e
    with pdf.PdfDocument(path) as doc:
        if pages is None and len(doc) > MAX_IMAGES:
            raise ValueError("Large PDF. Select at most 16 pages using --pages 1,3,5")
        chosen = list(range(1, len(doc) + 1)) if pages is None else list(pages)
        if not 1 <= len(chosen) <= MAX_IMAGES or any(
            type(i) is not int or i < 1 or i > len(doc) for i in chosen
        ):
            raise ValueError(f"Select 1–16 pages in the range 1 to {len(doc)}")
        for i in chosen:
            page = doc[i - 1]
            try:
                bitmap = page.render(scale=min(2.0, 1280 / max(page.get_size())))
                try:
                    yield i, bitmap.to_pil().convert("RGB").copy()
                finally:
                    bitmap.close()
            finally:
                page.close()


def read_request(path, *, question="Compare the supplied evidence.", pages=None):
    """Read text, local PDF, image or chat JSON. Never fetch user media from URLs."""
    path = Path(path)
    suffix = path.suffix.lower()
    if pages is not None and suffix != ".pdf":
        raise ValueError("--pages applies to a PDF")
    media = []

    def picture(name, im):
        if (
            len(media) >= MAX_IMAGES
            or sum(x.width * x.height for _, x in media) + im.width * im.height > MAX_PIXELS
        ):
            raise ValueError("Reduce the request to 16 images and 32 megapixels in total")
        media.append((name, im))
        return {"type": "image", "image": im}

    def load(p):
        with Image.open(p) as src:
            if src.width * src.height > MAX_PIXELS or getattr(src, "n_frames", 1) > 1:
                raise ValueError("Use a single still image up to 32 megapixels")
            return picture(p.name, ImageOps.exif_transpose(src).convert("RGB"))

    def local_ref(part):
        kind = part.get("type")
        if kind == "text" and isinstance(part.get("text"), str):
            return {"type": "text", "text": part["text"]}
        if kind not in ("image", "image_url"):
            raise ValueError("Expected text, image or image_url blocks")
        ref = part.get("path", part.get("image", part.get("image_url", part.get("url"))))
        if isinstance(ref, dict):
            ref = ref.get("url")
        if (
            not isinstance(ref, str)
            or not ref
            or ":" in ref
            or Path(ref).is_absolute()
            or ref.startswith(("/", "\\"))
        ):
            raise ValueError("Use local image paths relative to the request file")
        base = path.resolve().parent
        child = (base / ref).resolve()
        if not child.is_relative_to(base):
            raise ValueError("Images must be inside the request directory")
        return load(child)

    tools = None
    if suffix == ".json":
        request = json.loads(path.read_text("utf8"))
        if isinstance(request, dict):
            tools = request.get("tools")
            request = request.get("messages")
        if not isinstance(request, list) or not request:
            raise ValueError("Supply a nonempty messages list")
        if tools is not None and (
            not isinstance(tools, list)
            or any(
                not isinstance(t, dict)
                or not isinstance(t.get("function"), dict)
                or not isinstance(t["function"].get("name"), str)
                or not t["function"]["name"]
                for t in tools
            )
        ):
            raise ValueError("Expected a list of tools with function.name")
        messages = []
        for m in request:
            if not isinstance(m, dict) or not isinstance(m.get("role"), str) or not m["role"]:
                raise ValueError("Each message must have a role")
            body = m.get("content")
            if isinstance(body, list) and all(isinstance(x, dict) for x in body):
                body = [local_ref(part) for part in body]
            elif body is None and m.get("tool_calls"):
                body = ""
            elif not isinstance(body, str):
                raise ValueError("Message content must be text or an array of supported blocks")
            messages.append({**m, "content": body})
    elif suffix in (".md", ".txt"):
        messages = [{"role": "user", "content": path.read_text("utf8")}]
    else:
        parts = (
            [picture(f"Page {i}", im) for i, im in render_pages(path, pages)]
            if suffix == ".pdf"
            else [load(path)]
        )
        messages = [{"role": "user", "content": parts + [{"type": "text", "text": question}]}]
    return messages, tools, media
