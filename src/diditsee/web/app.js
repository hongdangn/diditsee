"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const { trace, assets } = JSON.parse($("trace").textContent);
  const { source: s, runs, diff } = trace;
  const video = s.kind === "video",
    times = s.times,
    last = times.length - 1;
  const frames = assets.source || {},
    preview = Object.keys(frames)
      .map(Number)
      .sort((a, b) => a - b);
  const perPage = 24,
    selected = "Selected",
    fmt = (t) => t.toFixed(3) + "s";
  const dims = (size) => size.join(" × ");
  const pretty = {
    captured: "Captured batch",
    provided: "Imported indices",
    native: "Native sampling",
    uniform: "Uniform sampling",
    cover: "Evidence replay",
    blind: "Gray control",
    timestamps: "PTS replay",
    image: "Image",
    transformers: "Transformers",
    vllm: "vLLM",
    preview: "Preview",
  };
  const text = (id, value) => {
    $(id).textContent = value;
  };
  function el(tag, value, style = "") {
    const node = document.createElement(tag);
    node.className = style;
    if (value != null) node.textContent = String(value);
    return node;
  }
  function button(label, action, style = "") {
    const node = el("button", label, style);
    node.onclick = action;
    return node;
  }
  function toggle(node, on) {
    node.setAttribute("aria-pressed", String(on));
  }
  function nearest(list, t) {
    let a = 0,
      b = list.length - 1;
    while (a < b) {
      const m = (a + b) >> 1;
      if (times[list[m]] < t) a = m + 1;
      else b = m;
    }
    return a > 0 && Math.abs(times[list[a - 1]] - t) <= Math.abs(times[list[a]] - t) + 1e-10 ? a - 1 : a;
  }
  function at(t) {
    let a = 0,
      b = last;
    while (a < b) {
      const m = Math.ceil((a + b) / 2);
      if (times[m] > t) b = m - 1;
      else a = m;
    }
    return a;
  }
  function table(headers, rows) {
    const tbl = el("table"),
      head = el("tr");
    headers.forEach((h) => head.append(el("th", h)));
    tbl.append(head);
    for (const row of rows) {
      const tr = el("tr");
      row.forEach((value) => {
        const td = el("td");
        if (value instanceof Node) td.append(value);
        else td.textContent = value ?? "—";
        tr.append(td);
      });
      tbl.append(tr);
    }
    return tbl;
  }
  let index = 0,
    r = runs[0],
    current = 0,
    pos = 0,
    playing = false,
    handle,
    prevTime;
  let view = 0;
  let tab = trace.probe ? "Pixel test" : video ? "Frames" : runs[0].view_count > 1 ? "Views" : "Input",
    filter = selected,
    page = 0,
    slots = new Set(),
    items = [];
  const pictured = (i, j) =>
    assets.processed?.[index]?.[j] || (r.backend === "preview" && !r.max_edge ? frames[i] : null);
  function picture(id, bytes) {
    const img = $(id);
    img.hidden = !bytes;
    $(id + "Empty").hidden = !!bytes;
    if (bytes) {
      if (img.bytes !== bytes) {
        img.src = "data:image/jpeg;base64," + bytes;
        img.bytes = bytes;
      }
    } else {
      text(id + "Empty", "No preview in this trace");
    }
  }
  function draw() {
    const l = preview.length ? preview[nearest(preview, times[current])] : current;
    const j = nearest(r.indices, times[current]),
      i = r.indices[j];
    picture("left", frames[l]);
    picture("right", pictured(i, video ? j : view));
    text(
      "leftTag",
      video ? (l === current ? "" : "Preview ") + "#" + l + "  ·  " + fmt(times[l]) : "Original",
    );
    text(
      "rightTag",
      video
        ? "#" + i + "  ·  " + fmt(times[i])
        : r.view_count > 1
          ? viewName(view)
          : r.backend === "preview"
            ? "Input"
            : "Processed",
    );
    text(
      "distance",
      i === current
        ? "Frame selected"
        : "Nearest " +
            (times[i] > times[current] ? "+" : "") +
            Math.round((times[i] - times[current]) * 1000) +
            " ms",
    );
    $("seek").value = pos;
    $("cursor").style.left = (pos / (s.duration || 1)) * 100 + "%";
    text("clock", fmt(pos));
    document
      .querySelectorAll(".tile")
      .forEach((n) =>
        n.classList.toggle("active", Number(n.dataset.id) === (filter === selected ? i : current)),
      );
  }
  function jump(t, frame = null) {
    pos = Math.max(0, Math.min(t, s.duration));
    current = frame ?? at(pos);
    draw();
  }
  function go(i) {
    stop();
    jump(times[i], i);
  }
  function stop() {
    cancelAnimationFrame(handle);
    playing = false;
    text("play", "");
    $("play").setAttribute("aria-label", "Play");
  }
  function play() {
    if (!video) return;
    if (playing) {
      stop();
      return;
    }
    if (pos >= s.duration) jump(0);
    playing = true;
    text("play", "");
    $("play").setAttribute("aria-label", "Pause");
    prevTime = performance.now();
    function tick(t) {
      jump(pos + (Math.max(0, t - prevTime) / 1000) * Number($("speed").value));
      prevTime = t;
      if (pos < s.duration) handle = requestAnimationFrame(tick);
      else stop();
    }
    handle = requestAnimationFrame(tick);
  }
  function eventJump(e) {
    stop();
    const t = (e.start + e.end) / 2;
    if (e.hits.length) go(e.hits[nearest(e.hits, t)]);
    else {
      const i = at(t);
      if (times[i] < e.start && i < last && times[i + 1] < e.end) go(i + 1);
      else jump(t);
    }
  }
  function summary() {
    $("stats").replaceChildren();
    const labels = video
      ? [
          ["Selected", r.selected],
          ["Skipped", r.skipped],
          ["Repeated", r.repeats],
          ["Visual tokens", r.tokens ?? "—"],
        ]
      : [
          ["Input width", r.input_size[0]],
          ["Input height", r.input_size[1]],
          ["Prompt tokens", r.prompt_tokens ?? "—"],
          ["Visual tokens", r.tokens ?? "—"],
        ];
    for (const [label, val] of labels) {
      const node = el("div", null, "metric");
      node.append(el("small", label), el("strong", val));
      $("stats").append(node);
    }
    text("backend", pretty[r.backend]);
    $("eventsBox").hidden = !video;
    text("hitCount", r.events.length ? r.covered + " / " + r.events.length + " hit" : "");
    $("events").replaceChildren();
    if (!r.events.length) $("events").append(el("small", "No windows in this run."));
    for (const e of r.events) {
      const btn = button(null, () => eventJump(e), "event" + (e.covered ? " hit" : ""));
      const box = el("div");
      box.append(el("strong", e.label), el("code", e.start.toFixed(3) + " – " + fmt(e.end)));
      btn.append(box, el("b", !e.available ? "No frame" : e.covered ? "Hit" : "Missed"));
      btn.title = e.hits.length + " distinct samples from " + e.available + " source frame starts";
      $("events").append(btn);
    }
    $("answerBox").hidden = r.answer == null;
    text("answer", r.answer || "(Empty generation)");
    const notes = [];
    if (r.adjustment) notes.push(r.adjustment);
    if (r.layout_warning) notes.push(r.layout_warning);
    if (r.over_budget)
      notes.push(
        "Prompt budget exceeded. " +
          r.prompt_tokens +
          " tokens exceed the limit of " +
          r.prompt_limit +
          ". Generation was skipped.",
      );
    if (r.requested_frames && r.selected !== r.requested_frames)
      notes.push("Requested " + r.requested_frames + " frames. The sampler returned " + r.selected + ".");
    if (r.time_collisions)
      notes.push(
        "Timestamp collision. " +
          r.time_collisions +
          " additional reference times share prompt labels with earlier times.",
      );
    if (r.control)
      notes.push("Gray control. Original pixels were removed. Event hits refer only to sampled times.");
    if (preview.length && preview.length < times.length)
      notes.push(
        "Sparse preview. The source panel shows the closest embedded thumbnail. Times and coverage use the full index.",
      );
    if (!preview.length) notes.push("Metadata only. Compare two HTML reports to include pixels.");
    if (r.mode === "provided")
      notes.push("Frame indices supplied by the caller. Verify source order against your decoder.");
    if (r.mode === "captured") notes.push("Captured batch. Source frame mapping comes from the caller.");
    if (s.timing === "estimated")
      notes.push("Missing source timestamps. Times are estimated from the stream frame rate.");
    if (s.vfr && r.max_error != null)
      notes.push("Variable cadence detected. Inspect the timeline against the prompt timestamps.");
    if (r.backend === "preview")
      notes.push("Sampling preview only. Use a model backend to inspect tensors and prompt tokens.");
    if (video && r.grid && r.max_error == null)
      notes.push("The number of prompt timestamps differs from the temporal grid.");
    if (diff && !diff.same_evidence) notes.push("The two runs use different event windows.");
    if (runs.length === 2 && runs[0].question !== runs[1].question)
      notes.push("These runs use different questions.");
    $("warnings").hidden = !notes.length;
    text("warnings", notes.join("\n"));
  }
  function timeline() {
    if (!video) return;
    $("marks").replaceChildren();
    $("seek").max = s.duration;
    text("total", "/ " + fmt(s.duration));
    text(
      "density",
      preview.length === times.length
        ? "All source frames"
        : preview.length + " / " + times.length + " source previews",
    );
    $("ruler").replaceChildren();
    for (let j = 0; j <= 4; j++)
      $("ruler").append(el("span", Number(((j * s.duration) / 4).toFixed(2)) + "s"));
    const mark = (t, w) => {
      const m = el("i", null, w ? "window" : "");
      m.style.left = (t / s.duration) * 100 + "%";
      if (w) m.style.width = (w / s.duration) * 100 + "%";
      $("marks").append(m);
    };
    $("evkey").hidden = !r.events.length;
    r.events.forEach((e) => mark(e.start, e.end - e.start));
    slots.forEach((i) => mark(times[i]));
  }
  function gallery() {
    $("filters").replaceChildren();
    for (const name of [selected, "Skipped", "All"]) {
      const node = button(name, () => {
        page = 0;
        filter = name;
        gallery();
      });
      toggle(node, name === filter);
      $("filters").append(node);
    }
    items =
      filter === selected
        ? r.indices
        : Array.from(times.keys()).filter((i) => filter === "All" || !slots.has(i));
    const pages = Math.ceil(items.length / perPage);
    page = Math.max(0, Math.min(pages - 1, page));
    text("frameCount", items.length + (items.length === 1 ? " frame" : " frames"));
    $("pagination").hidden = pages <= 1;
    $("back").disabled = !page;
    $("more").disabled = page + 1 >= pages;
    text("page", page + 1 + " / " + pages);
    $("strip").replaceChildren();
    items.slice(page * perPage, (page + 1) * perPage).forEach((i, n) => {
      const btn = button(null, () => go(i), "tile");
      btn.dataset.id = i;
      const bytes = filter === selected ? pictured(i, page * perPage + n) : frames[i];
      const im = el(bytes ? "img" : "span", bytes ? null : "", bytes ? "" : "blank");
      if (bytes) {
        im.alt = "";
        im.src = "data:image/jpeg;base64," + bytes;
      }
      btn.title = (slots.has(i) ? "Selected" : "Skipped") + (bytes ? "" : " • Preview omitted");
      const label = el("code");
      label.append(el("span", "#" + i), el("span", fmt(times[i])));
      btn.append(im, label);
      if (r.events.some((e) => times[i] >= e.start && times[i] < e.end)) btn.append(el("em"));
      $("strip").append(btn);
    });
    draw();
  }
  // This workspace is a scratch copy. Observations and saved answers stay immutable.
  const scratch = runs[0].events.map(({ start, end, label }) => ({ start, end, label }));
  const idList = video ? Array.from(times.keys()) : [];
  function download(value, name) {
    const link = el("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }));
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1500);
  }
  function lab(pane) {
    function field(name, initial, type = "number") {
      const label = el("label", name),
        input = el("input");
      input.type = type;
      input.value = initial;
      input.required = true;
      if (type === "number") {
        input.step = "any";
        input.min = 0;
        input.max = s.duration;
      } else input.maxLength = 160;
      label.append(input);
      form.append(label);
      return input;
    }
    const form = el("form", null, "editor");
    const name = field("Event label", "Event " + (scratch.length + 1), "text");
    const start = field("Start (s)", times[current]);
    const end = field("End (s)", Math.min(s.duration, Number((times[current] + 0.25).toFixed(9))));
    const add = button("Add event", null, "primary");
    add.type = "submit";
    form.append(add);
    const note = el("small");
    note.setAttribute("role", "status");
    form.onsubmit = (e) => {
      e.preventDefault();
      if (start.valueAsNumber >= end.valueAsNumber || !name.value.trim()) {
        note.textContent = "Choose a label and an end time after the start.";
        return;
      }
      if (scratch.length >= 256) {
        note.textContent = "Use at most 256 events.";
        return;
      }
      scratch.push({ label: name.value.trim(), start: start.valueAsNumber, end: end.valueAsNumber });
      renderTab();
    };
    const actions = el("div", null, "labActions");
    const save = button("Save events", () =>
      download({ schema: "diditsee/events/1", sha256: s.sha256, events: scratch }, "events.json"),
    );
    save.disabled = !scratch.length;
    actions.append(
      button("Start at playhead", () => {
        start.value = times[current];
        end.value = Math.min(s.duration, Number((times[current] + 0.25).toFixed(9)));
      }),
      button("End at playhead", () => {
        end.value = pos;
      }),
      el("span", null, "fill"),
      save,
    );
    pane.append(
      el(
        "p",
        "Check a new window against every run. Edits stay here until you save events for reuse with --events events.json.",
        "note",
      ),
      form,
      note,
      actions,
    );
    if (!scratch.length) return;
    const hits = (arr, e) => arr.some((i) => times[i] >= e.start && times[i] < e.end);
    const data = scratch.map((e, i) => [
      button(e.label, () => {
        stop();
        jump((e.start + e.end) / 2);
      }),
      fmt(e.start) + " – " + fmt(e.end),
      ...runs.map((a) => (hits(a.indices, e) ? el("b", "Hit", "ok") : "Miss")),
      button("Remove", () => {
        scratch.splice(i, 1);
        renderTab();
      }),
    ]);
    pane.append(table(["Event", "Window", ...runs.map((_, i) => "Run " + "AB"[i]), ""], data));
    if (last < 1) return;
    const grid = el("div", null, "budget");
    const message = el("p", null, "result");
    pane.append(
      el("h3", "Uniform sampling by frame budget"),
      el(
        "small",
        "Each cell is a simulated frame count. Green covers every marked event. Click a count to see the selected times. No model runs in the browser.",
      ),
      grid,
      message,
    );
    for (let n = 2; n <= Math.min(64, times.length); n++) {
      const plan = Array.from({ length: n }, (_, j) => nearest(idList, (j * times[last]) / (n - 1)));
      const hit = scratch.filter((e) => hits(plan, e)).length;
      const item = button(
        n,
        () => {
          for (const node of grid.children) toggle(node, item === node);
          message.textContent =
            hit +
            "/" +
            scratch.length +
            " windows hit   ·   --sampling uniform --frames " +
            n +
            "   ·   " +
            plan.map((i) => fmt(times[i])).join(", ");
        },
        hit === scratch.length ? "full" : hit ? "partial" : "",
      );
      item.title = hit + "/" + scratch.length + " windows hit";
      item.setAttribute("aria-label", n + " frames, " + item.title);
      grid.append(item);
    }
    const best = grid.querySelector(".full");
    if (best) best.click();
    else message.textContent = "No tested count covers every marked event.";
  }
  function viewName(j) {
    return (j === r.global_view ? "Global" : "Tile") + " · " + (j + 1) + " / " + r.view_count;
  }
  function viewGallery(pane) {
    pane.append(
      el(
        "p",
        "These are the actual normalized input views converted back to RGB for display. Select a view, then click the model input above to enlarge it.",
        "note",
      ),
    );
    const grid = el("div", null, "views");
    for (let j = 0; j < r.view_count; j++) {
      const btn = button(
        null,
        () => {
          view = j;
          for (const node of grid.children) toggle(node, node === btn);
          draw();
        },
        "viewButton",
      );
      const bytes = assets.processed?.[index]?.[j];
      if (bytes) {
        const im = el("img");
        im.alt = "";
        im.src = "data:image/jpeg;base64," + bytes;
        btn.append(im);
      }
      toggle(btn, j === view);
      btn.append(el("code", viewName(j)));
      grid.append(btn);
    }
    pane.append(grid);
  }
  function probability(p) {
    const bar = el("div", null, "probability");
    const track = el("span");
    const fill = el("i");
    fill.style.width = 100 * p + "%";
    track.append(fill);
    bar.append(track, el("code", p < 0.0001 ? "<0.01%" : (100 * p).toFixed(2) + "%"));
    return bar;
  }
  function controlPane(pane) {
    const rows = trace.probe.decisions;
    const group = el("div", null, "outcomes");
    runs.forEach((run, i) => {
      const btn = button(null, () => activate(i));
      btn.append(
        el("small", i ? "B  ·  GRAY CONTROL" : "A  ·  ORIGINAL"),
        el("strong", run.answer || "(Empty generation)"),
      );
      toggle(btn, index === i);
      group.append(btn);
    });
    pane.append(group);
    const title = diff.tensor_sha256
      ? "Inputs identical. The control did not change the tensor."
      : diff.answer
        ? "Same decoded answer"
        : "Decoded answer changed";
    pane.append(
      el("h3", title),
      el(
        "p",
        "Run B replaces the source pixels with mid-gray before preprocessing. Prompt IDs, sampled positions and tensor shape are held fixed. An unchanged answer alone cannot establish that the model ignored the image.",
        "note",
      ),
    );
    if (!rows.length) {
      pane.append(el("small", "No comparable unforced decisions were recorded."));
      return;
    }
    pane.append(
      el("h3", "How did the original token’s probability change?"),
      el(
        "p",
        "Compare the probability of A’s token under both inputs. Each bit means a factor of two. The table ends at the first different choice, before the text histories diverge. Forced steps are omitted. Up to " +
          trace.probe.step_limit +
          " steps are recorded.",
        "tip",
      ),
    );
    const tok = (t) => el("code", JSON.stringify(t));
    pane.append(
      table(
        ["Step", "A chose", "B chose", "P(A token) · original", "P(A token) · gray", "Log₂ ratio"],
        rows.map((d) => [
          d.step,
          tok(d.token),
          tok(d.alternative),
          probability(d.original),
          probability(d.control),
          el("b", (d.bits > 0 ? "+" : "") + d.bits.toFixed(2) + " bits", d.bits > 0 ? "ok" : ""),
        ]),
      ),
    );
  }
  let windowMs = Math.min(250, s.duration * 1000);
  function riskPane(pane) {
    const row = el("div", null, "editor");
    const label = el("label", "Event duration (ms)");
    const dur = el("input");
    dur.type = "number";
    dur.min = "0";
    dur.max = s.duration * 1000;
    dur.step = "any";
    dur.value = windowMs;
    label.append(dur);
    row.append(label);
    const output = el("div");
    output.setAttribute("aria-live", "polite");
    function update() {
      output.replaceChildren();
      const ms = dur.valueAsNumber;
      if (!(ms > 0 && ms <= s.duration * 1000)) {
        output.append(el("small", "Enter a duration greater than zero and no longer than the video."));
        return;
      }
      windowMs = ms;
      const w = Math.min(ms / 1000, s.duration);
      const records = runs.map((run, i) => {
        const points = [0, ...run.indices.map((j) => times[j]), s.duration];
        let a = 0,
          b = 0,
          miss = 0;
        for (let j = 1; j < points.length; j++) {
          const gap = points[j] - points[j - 1];
          miss += Math.max(0, gap - w);
          if (gap > b - a) {
            a = points[j - 1];
            b = points[j];
          }
        }
        const rate =
          w === s.duration
            ? Number(!run.indices.some((j) => times[j] < s.duration))
            : Math.min(1, miss / (s.duration - w));
        return [
          "AB"[i],
          run.unique,
          probability(rate),
          fmt(b - a),
          button(fmt(a) + " – " + fmt(b), () => {
            activate(i);
            jump((a + b) / 2);
          }),
        ];
      });
      output.append(
        table(["Run", "Unique samples", "Miss probability", "Longest gap", "Jump to midpoint"], records),
      );
    }
    dur.oninput = update;
    for (const v of [100, 250, 500, 1000]) {
      if (v <= s.duration * 1000)
        row.append(
          button(v + " ms", () => {
            dur.value = v;
            update();
          }),
        );
    }
    pane.append(
      el("h3", "Could a short event fall between samples?"),
      el(
        "p",
        "Assume an event starts uniformly in time and ends within the video. A hit requires a sampled frame start inside the event. This calculation measures timing alone, independent of the annotations and model answers.",
        "note",
      ),
      row,
      output,
      el(
        "small",
        "The calculation includes gaps at both ends of the clip. A gray control keeps the original sampling times.",
      ),
    );
    update();
  }

  function details() {
    const pane = $("details");
    pane.replaceChildren();
    if (tab === "Views") return viewGallery(pane);
    if (tab === "Pixel test") return controlPane(pane);
    if (tab === "Miss risk") return riskPane(pane);
    if (tab === "Event lab") {
      lab(pane);
      return;
    }
    if (tab === "Timestamps") {
      if (!r.groups) {
        pane.append(el("p", "Select a model backend to inspect how it encodes time."));
        return;
      }
      pane.append(
        el(
          "div",
          r.family === "internvl"
            ? "This prompt numbers frames in order. No time in seconds is encoded."
            : r.family === "llava"
              ? "The prompt uses video placeholders without timestamp labels."
              : r.family === "smolvlm2"
                ? "This processor labels each frame in whole minutes and seconds. Multiple timestamps can collapse to the same label."
                : "Reference times are group midpoints. Qwen rounds to tenths of a second. Padding repeats the final frame.",
          "note",
        ),
      );
      pane.append(
        table(
          ["Group", "Source frames", "Reference", "In prompt", "Absolute error"],
          r.groups.map((g, i) => [
            button("#" + i, () => go(g.indices[0])),
            g.indices.join(", "),
            fmt(g.pts),
            g.timestamp == null ? null : fmt(g.timestamp),
            g.error == null ? null : (1000 * g.error).toFixed(2) + " ms",
          ]),
        ),
      );
    } else if (tab === "Input") {
      pane.append(el("small", "Question"), el("p", r.question));
      if (r.prompt) pane.append(el("pre", r.prompt));
      pane.append(
        table(
          ["Property", "Observed value"],
          [
            ["File SHA-256", s.sha256],
            ["Frame timing", s.timing],
            ["Input resolution", dims(r.input_size)],
            ["Processor family", r.family],
            ["Preprocessing adjustment", r.adjustment],
            ["Image views", r.view_count],
            ["Control", r.control],
            ["Model", r.model],
            ["Hub revision", r.revision],
            ["Processor output", r.processed_size && dims(r.processed_size)],
            ["Patch grid (T × H × W)", r.grid && dims(r.grid)],
            ["Temporal padding", r.padding],
            ["Visual tokens", r.tokens],
            ["Prompt tokens", r.prompt_tokens],
            ["Timestamp clock", r.clock],
            ["BF16 SHA-256", r.bf16_sha256],
            ["Normalized BF16 SHA-256", r.normalized_bf16_sha256],
            ["Generation cast", r.pixel_cast],
            ["Visual tensor", r.tensor_shape && dims(r.tensor_shape) + " · " + r.dtype],
            ["Tensor SHA-256", r.tensor_sha256],
            ["Auxiliary input SHA-256", r.auxiliary_sha256],
            ["Prompt IDs SHA-256", r.prompt_sha256],
            [
              "Runtime",
              Object.entries({ ...r.runtime, ...r.versions })
                .map(([k, v]) => k + " " + v)
                .join(", "),
            ],
          ],
        ),
      );
    } else if (tab === "Compare") {
      const verdict = (x) => (x == null ? "Unavailable" : x ? "Equal" : "Different");
      pane.append(
        el(
          "div",
          "Frame overlap " +
            (100 * diff.jaccard).toFixed(1) +
            "%   ·   Frame order " +
            verdict(diff.same_order) +
            "   ·   Visual tensor " +
            verdict(diff.tensor_sha256) +
            "   ·   After BF16 conversion " +
            verdict(diff.bf16_sha256) +
            (diff.normalized_bf16_sha256 == null ? "" : "   ·   Normalized BF16 " + verdict(diff.normalized_bf16_sha256)) +
            "   ·   Prompt IDs " +
            verdict(diff.prompt_sha256),
          "note",
        ),
      );
      const fields = [
        ["Backend", (a) => pretty[a.backend]],
        ["Model", (a) => a.model],
        ["Sampling", (a) => pretty[a.mode]],
        ["Tensor dtype", (a) => a.dtype],
        ["Selected slots", (a) => a.selected],
        ["Skipped frames", (a) => a.skipped],
        ["Visual tokens", (a) => a.tokens],
        ["Prompt tokens", (a) => a.prompt_tokens],
        ["Image views", (a) => a.view_count],
        ["Events hit", (a) => (a.events.length ? a.covered + " / " + a.events.length : null)],
        [
          "Max timestamp error",
          (a) => (a.max_error == null ? null : (a.max_error * 1000).toFixed(2) + " ms"),
        ],
        ["Question", (a) => a.question],
        ["Answer", (a) => a.answer],
      ];
      pane.append(
        table(
          ["Measurement", "Run A", "Run B"],
          [
            ...fields.map(([name, f]) => [name, ...runs.map(f)]),
            ["Exclusive frames", diff.only_a.join(", ") || "None", diff.only_b.join(", ") || "None"],
          ],
        ),
      );
      pane.append(
        el(
          "small",
          "Hashes measure exact representation equality. A difference can reflect rounding. Event hits measure sampling, not recognition.",
        ),
      );
    }
  }
  function renderTab() {
    $("tabs").replaceChildren();
    const choices = video ? ["Frames", "Timestamps", "Input"] : ["Input"];
    if (trace.probe) choices.unshift("Pixel test");
    if (r.view_count > 1) choices.unshift("Views");
    if (tab === "Views" && !(r.view_count > 1)) tab = "Input";
    if (diff) choices.push("Compare");
    if (video) choices.push("Miss risk");
    if (video) choices.push("Event lab");
    choices.forEach((name) => {
      const node = button(name, () => {
        tab = name;
        renderTab();
      });
      toggle(node, tab === name);
      $("tabs").append(node);
    });
    $("frames").hidden = tab !== "Frames";
    $("details").hidden = tab === "Frames";
    if (tab === "Frames") gallery();
    else details();
  }
  function activate(i) {
    stop();
    index = i;
    r = runs[i];
    view = r.global_view ?? 0;
    slots = new Set(r.indices);
    page = 0;
    $("modes").replaceChildren();
    runs.forEach((a, k) => {
      const btn = button(null, () => activate(k));
      const label = trace.probe
        ? k
          ? "Gray control"
          : "Original"
        : diff && runs[0].backend !== runs[1].backend
          ? pretty[a.backend]
          : diff && runs[0].model !== runs[1].model && a.family
            ? a.family
            : pretty[a.mode];
      btn.append(el("b", "AB"[k]), document.createTextNode(label));
      toggle(btn, k === i);
      $("modes").append(btn);
    });
    text(
      "subtitle",
      [
        r.model || "Sampling preview",
        ...(video
          ? [times.length + " frames", Number(s.fps.toFixed(3)) + " fps", fmt(s.duration)]
          : ["Still image"]),
      ].join("   ·   "),
    );
    text(
      "rightTitle",
      r.backend === "preview"
        ? video
          ? "Nearest sample"
          : "Image input"
        : video
          ? "Nearest model input"
          : "Model input",
    );
    text("inputSize", dims(r.processed_size || r.input_size));
    summary();
    timeline();
    renderTab();
    draw();
  }
  text("file", s.name);
  text("sourceSize", dims([s.width, s.height]));
  document.title = s.name + " · DidItSee";
  $("transport").hidden = !video;
  if (!video) {
    text("title", "Image inspector");
    text("help", diff ? "A / B switch runs" : "");
  } else if (!diff) text("help", "Space to play · ← → step");
  $("play").onclick = play;
  $("prev").onclick = () => go(Math.max(0, current - 1));
  $("next").onclick = () => go(Math.min(last, current + 1));
  $("seek").oninput = (e) => {
    stop();
    jump(Number(e.target.value));
  };
  $("back").onclick = () => {
    page--;
    gallery();
  };
  $("more").onclick = () => {
    page++;
    gallery();
  };
  $("download").onclick = () => download(trace, "diditsee-trace.json");
  $("addEvent").onclick = () => {
    stop();
    tab = "Event lab";
    renderTab();
    $("details").scrollIntoView({ block: "nearest" });
  };
  for (const side of ["left", "right"]) {
    const img = $(side),
      card = img.parentElement;
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    card.setAttribute("aria-label", "Enlarge " + img.alt);
    card.onclick = () => {
      if (img.hidden) return;
      stop();
      $("big").src = img.src;
      text("zoomLabel", img.alt + " · " + $(side + "Tag").textContent);
      $("zoom").showModal();
    };
    card.onkeydown = (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        e.stopPropagation();
        card.click();
      }
    };
  }
  $("close").onclick = () => $("zoom").close();
  document.addEventListener("keydown", (e) => {
    if (
      $("zoom").open ||
      e.altKey ||
      e.ctrlKey ||
      e.metaKey ||
      ["INPUT", "SELECT"].includes(e.target.tagName)
    )
      return;
    if (e.key === " " && e.target.tagName !== "BUTTON") {
      e.preventDefault();
      play();
    }
    if (video && e.key === "ArrowLeft") $("prev").click();
    if (video && e.key === "ArrowRight") $("next").click();
    if (e.key.toLowerCase() === "a") activate(0);
    if (e.key.toLowerCase() === "b" && diff) activate(1);
  });
  activate(0);
  if (r.events.length) eventJump(r.events.find((e) => !e.covered) || r.events[0]);
})();
