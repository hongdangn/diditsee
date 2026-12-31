"""Rebuild the offline example index from paired traces. No inference or network."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {
    "internvl": "InternVL3.5 · 1B",
    "smolvlm2": "SmolVLM2 · 256M",
    "llava": "LLaVA-OneVision · 0.5B",
    "qwen": "Qwen3.5 · 0.8B",
    "qwen3vl": "Qwen3-VL · 2B",
    "florence": "Florence-2 · Base",
}

SHELL = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; base-uri 'none'">
<title>DidItSee · Experiments</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;background:#0c0f14;color:#eef3f8;font:15px/1.55 system-ui,sans-serif;padding:0 5% 56px;max-width:1290px}
header,section,nav{display:flex;align-items:center;gap:18px}
header{padding:22px 0;border-bottom:1px solid #28313c}
header strong{letter-spacing:-.045em;font-size:22px}
header small{margin-left:auto}
span,.tag{color:#53e0be}
header span{font:bold 26px monospace}
section{justify-content:space-between;margin:36px 0 32px;gap:4%}
section div{max-width:560px}
img{width:43%;border-radius:14px;border:1px solid #2c3442}
h1,h2,h3,p{margin:0 0 12px}
h1{font-size:clamp(30px,4vw,48px);line-height:1.1;letter-spacing:-.05em}
h2{font-size:23px;letter-spacing:-.03em;margin:22px 0 4px}
h3{font-size:17px;margin-bottom:5px;letter-spacing:-.02em}
p,small,footer{color:#adb8c7}
a{color:inherit;text-decoration:none}
.primary{display:inline-block;color:#091e1a;background:#53e0be;border-radius:7px;font-weight:650;padding:10px 17px;margin-top:5px}
.primary:hover{background:#8bf9de}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(295px,100%),1fr));gap:13px}
.card,nav a{background:#14181f;border:1px solid #2b3440;border-radius:11px;padding:17px;min-width:0}
.card{display:flex;flex-direction:column;gap:7px}
.card:hover,nav a:hover{border-color:#53e0be}
a:focus-visible{outline:3px solid #53e0be}
.card div{display:grid;grid-template-columns:66px 1fr;gap:8px;align-items:baseline}
.card b{font-size:14px;overflow-wrap:anywhere;font-weight:520}
.card small{font-size:12px}
.card .tag{margin-top:auto;padding-top:10px;font:12px/1.5 ui-monospace,monospace}
nav{align-items:stretch;flex-wrap:wrap;gap:10px}
nav a{flex:1 1 175px}
nav small{display:block}
footer{margin-top:28px;font-size:13px}
@media(max-width:710px){section{flex-direction:column-reverse;align-items:stretch;gap:17px;margin-top:22px}img{width:100%}}
</style>
<header><span>◉</span><strong>DidItSee</strong><small>0.3 / Offline examples</small></header>
<section>
<div><h1>Same 983 IDs. Different shipment.</h1>
<p>Reverse the same two PDF pages and compare the pixels, prompt IDs and two answers from Sico-GUI. The question always asks about the first shipment.</p>
<a class="primary" href="order.html">Compare page order ›</a></div>
<img src="slips.svg" alt="Two inspection slips in opposite orders. Order 6811 is on hold. Order 6812 is cleared.">
</section>
<h2>Trace a request or check a batch</h2>
<nav>
<a href="budget.html">Agent context ›<small>Find a missing tool result in DeepSeek</small></a>
<a href="tools.html">Tool declarations ›<small>Test whether Docling includes them</small></a>
<a href="labels.html">Training labels ›<small>Find two flawed rows in a batch</small></a>
<a href="demo.html">Video evidence ›<small>Recover a missed flash in eight frames</small></a>
</nav>
<h2>What happens when the pixels disappear?</h2>
<p>Open a run to compare the original input with a gray control. The video runs ask about the cable car’s color with three requested frames. Florence captions a still image. Each card shows the recorded answers.</p>
<div class="grid">__CARDS__</div>
<h2>Explore the input pipeline</h2>
<nav>
<a href="tiles.html">Image tiles ›<small>SmolVLM2 and LLaVA</small></a>
<a href="collisions.html">Time collisions ›<small>Whole-second labels</small></a>
<a href="clock.html">Timestamp replay ›<small>Variable-rate video</small></a>
<a href="precision.html">Backend precision ›<small>Uint8 and normalized Qwen pixels</small></a>
<a href="image.html">Single image ›<small>Qwen visual tokens</small></a>
</nav>
<footer>These are single synthetic examples. Sampling and preprocessing vary by checkpoint. Use the A and B keys inside an inspector to switch runs. All data stays local.</footer></html>
"""


def render():
    cards = []
    for key, title in LABELS.items():
        p = HERE / "probes" / (key + ".json")
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        a, b = data["runs"]
        kind = data["source"]["kind"]
        tag = "Frames " + ", ".join(map(str, a["indices"])) if kind == "video" else "Still image"
        cards.append(f"""<a href="probes/{key}.html" class="card">
<h3>{title} ›</h3>
<div><small>Original</small><b>{escape(a["answer"]) or "(Empty)"}</b></div>
<div><small>Gray</small><b>{escape(b["answer"]) or "(Empty)"}</b></div>
<span class="tag">{tag} · {a["tokens"]} visual tokens</span></a>""")
    return SHELL.replace("__CARDS__", "\n".join(cards))


if __name__ == "__main__":
    (HERE / "index.html").write_text(render(), encoding="utf-8")
