# DidItSee

**Inspect what reaches your LLM or VLM.** Compare the actual prompt IDs and input tensors. Find lost tool results, swapped pages, empty training targets and missed video evidence.

[Offline gallery](examples/index.html) · [Tested checkpoints](docs/inputs.md) · [Ecosystem survey](docs/ecosystem.md) · [Verification](docs/verification.md) · [Contributing](CONTRIBUTING.md)

![Order 6811 is on hold and order 6812 is cleared. Reverse the two page inputs and the first order changes.](examples/slips.svg)

**Same 983 prompt IDs. Two different correct answers.** We asked Microsoft Sico-GUI-0.8B for the disposition of the first shipment in a two-page PDF. We reversed the pages and asked again. The answer changed from **HOLD** to **CLEARED**. Only `pixel_values` changed among the processor outputs. A token-only regression test would have missed it.

Open the [recorded comparison](examples/order.html) or inspect its [JSON](examples/order.json). The same ID-preserving page swap occurred on all eight new vision processors. This is expected behavior for these same-sized pages. It demonstrates why media order belongs in input checks. See the [measurements and scope](docs/inputs.md).

## Start in under a minute

Extract the repository and open **[examples/index.html](examples/index.html)** locally. All reports are self-contained. GitHub shows their source. You can try these examples offline without Python, a GPU or any model files.

| If you work on… | Open this report | Try this |
| --- | --- | --- |
| PDFs, screenshots and multimodal evaluation | [Page order](examples/order.html) | Switch between runs, zoom into a slip and check the changed fingerprint. |
| Agents and context limits | [Tool result](examples/budget.html) | Search for `6811: HOLD`. Switch from Full to Kept. |
| Chat templates | [Tool declarations](examples/tools.html) | See what happens when the declaration is removed but history stays fixed. |
| Fine-tuning | [Training labels](examples/labels.html) | Filter on “no usable targets” and inspect the first broken row. |
| Model serving | [Backend precision](examples/precision.html) | Compare Qwen processor output before and after normalization. |
| Video evaluation | [Flash replay](examples/demo.html) | Press B to recover the missing event at the same frame budget. |

## Install

Use Python 3.11 or newer for models. The base package also supports Python 3.10. Run commands from the extracted directory. Python 3.12 was tested locally.

```bash
python -m pip install .
diditsee models
diditsee audit examples/inputs/train.jsonl --open
```

The training demo scans four post-collation rows, including one with no usable targets and one with extra labels. Add `--check` to exit 2 on a flagged row. Audit and saved-trace diff work without Transformers.

For checkpoint processing, install the optional dependencies. See [CPU wheels and vLLM setup](docs/environments.md). Hugging Face may download processor files on the first run. Weights are requested only by `--generate`.

```bash
python -m pip install ".[hf,pdf]"
diditsee trace examples/inputs/shipments.pdf --model gemma4 --against-pages 2,1 -o pages.html --open
diditsee trace examples/inputs/agent.json --model deepseek --context 372 --reserve 64 --require "6811: HOLD" -o agent.html
```

## Reproduce the page-order result

```bash
diditsee trace examples/inputs/shipments.pdf --model sico --against-pages 2,1 --question "What is the disposition of the first shipment? Answer HOLD or CLEARED only." --generate --max-tokens 56 -o shipments.html
```

Omit `--generate` to check the input difference without model weights. Use `--against second.json` for a second chat request. `--fail-on-change` makes an ID or tensor change fail CI. Inputs may be text, Markdown, local images, PDFs or a [messages/tools JSON file](examples/inputs/agent.json).

## Add it to an existing pipeline

```python
from diditsee import audit_batch, capture_inputs, diff_inputs

# Directly after a decoder-only training collator
for i, row in enumerate(audit_batch(batch)):
    if row["issues"]:
        print(i, row["issues"])

# At a single-request model boundary, including custom model families
a = capture_inputs(before, tokenizer=tokenizer)
b = capture_inputs(after, tokenizer=tokenizer)
print(diff_inputs(a, b))
```

`audit_batch` expects aligned, unshifted labels. Supply a trusted `expected_mask` to test assistant boundaries. `capture_inputs` accepts one ID sequence and numeric tensors. For an interactive comparison use `save_diagnostic(context_report(a, b), "diff.html")` from the same package. See [formats, assumptions and examples](docs/inputs.md).

### Save and compare across machines

```bash
diditsee trace examples/inputs/question.txt --model lfm3 -o a.html --json a.json
diditsee trace examples/inputs/question.txt --model lfm3 --no-generation-prompt -o b.html --json b.json
diditsee diff a.json b.json --fail-on-change
```

This deliberately changes the generation suffix. The diff shows the first mismatching ID. Run `diff` with the base install anywhere. Use `--check` to fail on diagnostic flags and `--force` to overwrite reports. Exit code 1 indicates an operational failure. A failed gate writes its report and exits 2. Invalid command syntax also exits 2.

## Model support

Version 0.3 adds 11 pinned checkpoints. Each new alias was tested with its actual native encoder. Eight vision aliases support ordered image and PDF traces plus single-image reconstruction with `inspect`. Three aliases cover text. All 17 aliases are listed by `diditsee models`.

| Aliases | Checkpoints | Verified here |
| --- | --- | --- |
| `qwen4`, `muse`, `glm` | Qwen4-35B-A3B, Muse Glimmer 1.5 30B, GLM-5.4 | Chat, tool probe, two-page comparison and still-image tensors |
| `gemma4`, `docling` | Gemma 4 E2B IT, Granite Docling v2 2B | Same input checks, including padded patches and tiles |
| `sico`, `minicpm`, `lfm3vl` | Sico-GUI 0.8B, MiniCPM-V 4.7 1B, LFM3-VL 2B | Same input checks plus local weight generation and gray controls |
| `deepseek`, `granite` | DeepSeek-V4.1-Flash-1214, Granite 4.2 3B | Text and tool prompt encoding |
| `lfm3` | LFM3 1.7B | Text and tool prompt encoding plus local weight generation |

**Qwen4** requires its custom processor. Install `python -m pip install ".[hf,qwen4]"` and review the [pinned source](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) before opting in with `--trust-remote-code`. The command never grants permission based on request JSON. Generation compatibility is only claimed where tested. The full [model matrix](docs/inputs.md) includes IDs and measured tool costs. In particular, passing tool data to a processor does not establish that the checkpoint is an agent.

### Single images and video

```bash
diditsee inspect examples/beacon.png --model minicpm -o image.html
diditsee inspect examples/summit.mp4 --frames 8 --event "3.875:4.125:Flash" --replay cover -o flash.html
```

The six original media aliases retain their pinned revisions for reproducibility. Their processors were regression-tested with Transformers 5.27.1. Their original generation examples remain in the [offline gallery](examples/index.html).

| CLI alias | Tested checkpoint | Media | Diagnostic detail |
| --- | --- | --- | --- |
| `smolvlm2` | [SmolVLM2-256M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct) | Image, video | Image tiles, whole-second timestamp collisions |
| `internvl` | [InternVL3.5-1B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-1B-HF) | Image, video | Frame ordinals, tiles, reported [video size adjustment](docs/experiments.md#internvl-video-size) |
| `llava` | [LLaVA-OneVision-Qwen2-0.5B-OV](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf) | Image, video | Any-resolution views and pooled video tokens |
| `florence` | [Florence-2-base](https://huggingface.co/florence-community/Florence-2-base) | Image | Encoder-decoder captioning and OCR |
| `qwen` | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | Image, video | Patch reconstruction, padding, prompt time replay |
| `qwen3vl` | [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | Image, video | Same Qwen diagnostics |

For the two original Qwen checkpoints, `--backend vllm` runs the vLLM multimodal processor on the controlled input. Generation uses Transformers. The other four integrations use Transformers throughout. Florence accepts `<CAPTION>`, `<DETAILED_CAPTION>`, `<MORE_DETAILED_CAPTION>` and `<OCR>`. Quote them in the shell.

To inspect the frame plan of another sampler, save ordered zero-based indices as JSON and run `diditsee inspect examples/summit.mp4 --indices examples/indices.json`. Add `--event START:END` to check coverage. Use `--events events.json` for event labels exported from the same media in Event lab.

### Test whether pixels change the answer

```bash
diditsee inspect examples/summit.mp4 --model internvl --frames 3 --question "What color is the cable car? Answer in one word." --generate --replay blind --max-tokens 10 --max-edge 384 -o colors.html --open
```

Run B replaces all selected RGB inputs with mid-gray. The tool checks prompt IDs, frame indices, tensor shape, dtype, visual token count and relevant visual metadata. It compares next-token probabilities while the decoded prefixes agree, including the first split. A stable answer by itself cannot tell you whether the model relied on the pixels.

Use `--device cuda` for a compatible GPU. For local-only runs pass `--model /path/to/checkpoint --offline` and set `HF_HUB_OFFLINE=1`. The separate `--max-edge` option resizes **before** model preprocessing and changes the experiment.

### Catch regressions in CI

```bash
diditsee compare examples/transformers.json examples/vllm.json --precision bf16 --fail-on-change -o backend.html
diditsee inspect examples/summit.mp4 --frames 8 --window-ms 250 --max-miss-rate 0.9 -o risk.html
```

| Check | Exit code 2 when |
| --- | --- |
| `--fail-on-miss` | Run A misses any marked event |
| `--window-ms 250 --max-miss-rate 0.2` | Run A's uniform-start miss probability exceeds 20% |
| `--max-prompt-tokens 2048` | Any measured prompt exceeds the budget. That run skips generation. |
| `--max-drift-ms 55` | A video run lacks prompt timestamps or exceeds 55 ms |
| `compare --fail-on-change` | Indices, layout, fingerprints or prompt IDs change |
| `compare --fail-on-change --precision bf16` | Same gate after converting visual values to BF16 |
| `compare --fail-on-change --precision normalized-bf16` | Compare current Qwen traces after accounting for deferred normalization |

Valid checks write reports before returning a failed gate. Operational errors return 1. Invalid CLI syntax also returns 2. Compare two HTML reports for interactive previews, or compare their JSON files for metrics alone. Both inputs must refer to exactly the same media.

## Media Python API

```python
from diditsee import inspect_video

report = inspect_video(
    "examples/summit.mp4",
    frames=8,
    evidence=[(3.875, 4.125, "Beacon flashes")],
    replay="cover",
)
print([run["coverage"] for run in report.runs])  # [0.0, 1.0]
print(report.risk(window=0.25))
report.save("trace.json")
report.show("inspection.html")
```

In Python, set `backend="transformers", model="llava"` explicitly to use a model. To inspect your own batch before generation, pass the same processor and its single-example PyTorch batch. This path keeps the original prompt and never resamples your input.

```python
from diditsee import inspect_batch

report = inspect_batch(
    "clip.mp4", inputs, processor,
    frame_indices=original_indices,  # before temporal padding
    evidence=[(1.0, 1.4, "Hand closes")],
)
report.save("actual-input.html")
```

For a still, omit `frame_indices` and `evidence`. Preserve the mapping from source frames yourself. See [capture assumptions](docs/measurements.md).

### Audit a video dataset on CPU

```bash
python examples/audit.py examples/events.jsonl --budgets 3 4 7 8 16 32 64
```

Each JSONL row contains a path relative to the manifest and windows, for example `{"file":"summit.mp4","events":[[3.875,4.125,"Beacon flashes"]]}`. Redirect the output to CSV or call `diditsee.sweep`. For this event, uniform budgets of 7 and 64 frames catch the flash. Budgets of 8 and 32 miss it. Changing the budget moves the grid.

## Scope and privacy

- The media inspector accepts one video or still. Request traces accept multiple images or rasterized PDF pages. No audio, hosted serving, streaming or attention attribution. A sampling hit measures input availability only. The control is an intervention on input pixels.
- HTML contains preview pixels, prompts, labels and answers. JSON omits pixel previews but may contain raw decoded prompts, reversible token IDs, labels, filenames, hashes and model responses. Review both before sharing. Use trusted local media, checkpoints and HTML files.
- [Measurement guide](docs/measurements.md) · [Model experiments](docs/experiments.md) · [Release checks](docs/verification.md) · [Contributing](CONTRIBUTING.md)

MIT licensed. Checkpoints are distributed separately under their respective terms.
