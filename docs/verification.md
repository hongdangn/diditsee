# Release verification · 0.3.0

Tested 31 December 2026 on Linux x86-64, Python 3.12.16 and CPU. The table counts unique test cases that passed. No CUDA runs, hosted inference, macOS or Windows checks were performed locally. The CI workflow is included for maintainers to run on GitHub.

| Group | Passed | Coverage |
| --- | ---: | --- |
| Base and PDF | 91 | File handling, label shifts, mask checks, CLI gates, time coverage, image order, JSON integrity and current/archived examples |
| Chromium | 9 | Desktop and narrow widths, offline reports, page reversal, text search, filters and original video controls |
| Transformers and model configuration | 50 | 21 original input checks, 11 current conversations, eight page pairs, eight reconstruction checks, one CLI gate and one custom code guard |
| Current local generation | 4 | Sico-GUI, MiniCPM-V 4.7, LFM3-VL and LFM3 with real weights |
| vLLM CPU | 2 | Qwen3.5 and Qwen3-VL, each covering a still image and a video |
| **Total** | **156** | **162 collected. Six legacy weight-generation tests excluded.** |

The six older generation tests and archived runs are retained. We did not reload their weights for 0.3. All six original processors were rerun. The previous generation checks are described in [the archived release notes](verification-0.2.md). No generation is claimed for the seven new processor-only checkpoints. The [matrix](inputs.md) records input lengths, model IDs and the order intervention. All four new single-file weights matched their published SHA-256 digests. See [verify_weights.py](../examples/verify_weights.py).

## Local environments

- Transformers 5.27.1, PyTorch 2.16.0+cpu, torchvision 0.29.2+cpu, PyAV 19.1.0, pypdfium2 5.16.1 and Pillow 13.0.0. The GLM-5.4 processor produced upstream NumPy array conversion deprecation warnings. Transformers also warns about configs for GLM-5.4 and DeepSeek-V4.1. Only their encoders were tested.
- vLLM 0.36.0+cpu, PyTorch 2.14.0+cpu and Transformers 5.27.1 in a separate environment. The normalization probe verified all 516,096 values, including the RGB 127 rounding case. See [measurement details](measurements.md#additional-image-layouts-and-backend-precision-in-03).
- Chromium 158 in headless mode via Playwright. All reports were opened locally. The supplied PDF is a synthetic fixture. No credentials or model weights are needed to read the saved reports.

## Reproduction

Set the local snapshot paths and opt-in variables described in [CONTRIBUTING.md](../CONTRIBUTING.md). The first test command requires both the processor and Chromium environments. The third command runs in the separate vLLM environment. Missing model directories cause individual tests to skip. Check the reported counts before comparing results.

```bash
python -m pytest -q -m "not inference and not vllm"
python -m pytest -q tests/test_current.py -m inference
DIDITSEE_VLLM=1 python -m pytest -q tests/test_integrations.py -m vllm
```

The [request study](../examples/study.py) and the [precision probe](../examples/precision.py) provide separate reproducible measurements. Differences between devices and library versions can affect raw hashes and generated text. The examples do not establish model rankings.
