# Contributing

Reproduce a failure with a small synthetic input. Include the command, expected observation, actual result, and relevant package versions. Keep private prompts, source media, credentials and checkpoint files out of issues.

## Core checks

```bash
python -m pip install -e ".[dev,pdf]"
ruff check src tests examples
ruff format --check src tests examples
python -m pytest -q -m "not browser and not hf and not inference and not vllm"
python -m build
```

These tests run without network access after installation. CI also checks the installed package, a built wheel and offline reports. The tests use the media fixtures in the source tree. Keep package assets under `src/diditsee/web/` and follow the existing mark-up slots in `index.html`. No frontend build is required.

## Browser tests

```bash
python -m pip install -e ".[browser,dev]"
python -m playwright install chromium --only-shell
DIDITSEE_BROWSER=1 python -m pytest -q -m browser
```

To use an existing Chromium executable, set `DIDITSEE_CHROMIUM` to its absolute path. Browser tests reject unexpected network requests and console errors.

## Real processor and inference tests

Use the environments in [the setup guide](docs/environments.md). These tests read existing local model directories. Missing paths skip the corresponding cases. If you set a path, failures are reported.

```bash
export HF_HUB_OFFLINE=1
export DIDITSEE_QWEN35=/path/to/Qwen3.5-0.8B
export DIDITSEE_QWEN3VL=/path/to/Qwen3-VL-2B-Instruct
export DIDITSEE_WEIGHTS=/path/to/Qwen3.5-0.8B
export DIDITSEE_SMOLVLM2=/path/to/SmolVLM2-256M-Video-Instruct
export DIDITSEE_INTERNVL=/path/to/InternVL3_5-1B-HF
export DIDITSEE_LLAVA=/path/to/llava-onevision-qwen2-0.5b-ov-hf
export DIDITSEE_FLORENCE=/path/to/Florence-2-base
export DIDITSEE_RUN_WEIGHTS=1
python -m pytest -q -m "hf or inference"
```

In the separate vLLM environment install pytest, set the same processor directories, and run `DIDITSEE_VLLM=1 python -m pytest -q -m vllm`. Local paths for the processor tests only need complete processor, template, tokenizer and architecture configuration. Set DIDITSEE_RUN_WEIGHTS only if the four added family directories and DIDITSEE_QWEN3VL contain complete weights. DIDITSEE_WEIGHTS enables Qwen3.5 generation independently. The saved tests use pinned synthetic examples. To rebuild the six paired traces, run `python examples/probe.py ALIAS --out examples/probes` once per original media alias, then `python examples/gallery.py`. Use this only when deliberately replacing the existing fixtures and review all the diffs.

## Review checklist

- Preserve frame order, duplicates, timestamps, and the distinction between original indices and padded slots.
- Add a failing test for every behavioral fix. Include exact boundary cases and malformed input.
- Keep local preview independent of torch, remote model downloads and external scripts.
- Document changes to the trace schema or the interpretation of a measurement.
- Never label a simulated selection as an observed model output.


## Current checkpoints

Use Python 3.12 and install the hf and pdf extras. Store official snapshots in folders named by alias. The following abbreviated example tests Gemma 4 and Sico-GUI locally. Each alias uses an environment variable with the uppercase alias after DIDITSEE_. The full list is in [the measurement table](docs/inputs.md).

```bash
export DIDITSEE_GEMMA4=/path/to/gemma4
export DIDITSEE_SICO=/path/to/sico
export HF_HUB_OFFLINE=1
python -m pytest tests/test_current.py -m hf -k "gemma4 or sico"
python examples/verify_weights.py sico "$DIDITSEE_SICO"
DIDITSEE_RUN_WEIGHTS=1 python -m pytest tests/test_current.py -m inference -k sico
```

For all current adapters, set the eleven matching paths and use `python -m pytest tests/test_current.py -m hf`. Qwen4 additionally requires the qwen4 extra and an explicit `DIDITSEE_ALLOW_QWEN4_CODE=1` after source review. Set `DIDITSEE_RUN_WEIGHTS=1` only when supplying complete weights for the selected generation cases. The four new inference tests use Sico-GUI, MiniCPM-V, LFM3-VL and LFM3. CI validates the base package and examples without downloading weights. Keep any real prompts and checkpoint files out of Git.
