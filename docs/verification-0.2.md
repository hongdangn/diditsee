# Release verification · 0.2.0

Local checks used Linux x86-64, Python 3.12, CPU execution and headless Chromium. All six pinned checkpoints supplied real weights. The release bundle contains code and example traces only. One set of weights was used at a time. The provided CI matrix covers additional platforms. CUDA, hosted servers, Windows and macOS were not exercised locally.

## Test groups

| Suite | Cases | Coverage |
| --- | ---: | --- |
| Core and example integrity | 66 | Presentation timestamps, frame plans, miss risk, evidence replay, CLI gates, trace export, bit calculations, media and recorded outputs |
| Browser | 7 | Desktop and mobile, player, keyboard, zoom, offline behavior, download, event editing, pixel test, image views, gallery and risk |
| Real Transformers processors | 21 | Six checkpoints, patch or tile layouts, color recovery, metadata, prompt expansion, fixed-plan replay, batch capture, invalid inputs and the pre-generation budget check |
| Generation | 6 | Image generation for all six checkpoints, Qwen3.5 video replay and a Florence caption control |
| vLLM | 2 | Qwen3.5 and Qwen3-VL processor parity on controlled frames and stills |
| **Total** | **102** | Run in separate environments as described in [CONTRIBUTING.md](../CONTRIBUTING.md). |

The video and still-image [Pixel test examples](../examples/index.html) were also generated separately using local Transformers weights. The six recorded pairs exercise a video for every video-capable alias and an image for Florence. Fixture tests verify the source digests, pair invariants, prompt equivalence, changed visual tensors, original and control text, and the calculation of probability ratios. Generated text can vary with the platform or runtime.

The fixed-budget evidence sampler is checked against exhaustive subset search for every triple of integer intervals on endpoints 0 through 5, with one to three available slots. The miss-risk calculation is checked against independent numerical integration over 20,001 possible start points for each of 40 seeded cases. The UI checks compare JavaScript results with the Python implementation.

## Runtime versions

- CPython 3.12.16, PyAV 19.1.0, Pillow 13.0.0, Transformers 5.5.4 and num2words 0.5.14.
- Transformers tests used PyTorch 2.9.1+cpu and torchvision 0.24.1+cpu.
- vLLM 0.19.1+cpu used PyTorch 2.10.0+cpu and torchvision 0.25.0+cpu. This adapter checks preprocessing only.
- The InternVL processor can emit upstream array conversion deprecation warnings. vLLM can emit PyTorch JIT deprecation warnings. Transformers also reports checkpoint generation defaults or unavailable optional acceleration on CPU.

## Checkpoint identity

[The registry](../src/diditsee/catalog.py) pins full Hub revisions. Each downloaded safetensors file was checked against the SHA-256 in the corresponding revision's Hub LFS metadata. To verify another checkout, use `python -m pip install ".[hf]"`, then `python examples/verify_weights.py ALIAS /path/to/snapshot`. This checks the file content against the recorded digest, without network access. It does not validate every tokenizer or configuration file.

| Alias | Revision prefix | Weight bytes | SHA-256 prefix |
| --- | --- | ---: | --- |
| `smolvlm2` | `9cda5c165b28` | 1,025,998,224 | `dcc8f4c00d30` |
| `internvl` | `9191dbccf312` | 2,121,890,856 | `11effd1da2fc` |
| `llava` | `74dd0bf867a4` | 1,787,445,680 | `07b3362c3412` |
| `florence` | `00921df66db7` | 463,178,864 | `62f3e696da74` |
| `qwen` | `2fc06364715b` | 1,746,942,600 | `04b1c301231d` |
| `qwen3vl` | `89644892e4d8` | 4,255,140,312 | `7de1838c87a5` |

## Interpreting differences

The two bundled Qwen3.5 backend traces agree on frame indices, prompt IDs, grid and BF16 values. Their visual values differ at FP32 precision. Comparisons at BF16 can hide small changes, so start with exact comparison. The native InternVL video transform required the [reported size adjustment](experiments.md#internvl-video-size). Florence uses the Transformers-native community conversion and exposes caption and OCR tasks. OCR prompt construction was tested, while the paired generation experiment uses captioning.

See [the experiment guide](experiments.md) for reproducible commands, measurements, known limitations and the distinction between preprocessor behavior and generated answers.
