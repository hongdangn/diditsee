# Environments and recipes

Run commands from the extracted repository. Base installation uses a local project path. You do not need a published package, API key or FFmpeg command-line installation when using the PyAV wheels.

## CPU preview

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
diditsee demo --open
```

On Windows PowerShell use `.\.venv\Scripts\Activate.ps1` instead of the activation command above. You can also use `.\.venv\Scripts\python.exe -m diditsee demo` without activation. To run again, choose another directory with `-o demo2` or deliberately replace your prior demo with `--force`.

## Transformers

For the tested Linux x86-64 CPU configuration, use Python 3.12 and a fresh virtual environment.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision==0.29.2
python -m pip install ".[hf,pdf]"
python -m pip check
diditsee inspect examples/summit.mp4 --backend transformers --frames 8 --max-edge 384 -o hf.html
```

For other platforms or CUDA, use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to install matched torch and torchvision versions, then install the hf extra. Preprocessing runs on CPU. Generation can use `--device cuda` and one locally loaded model. No model object is created without `--generate`.

When a repository ID is supplied, Transformers downloads the associated files on demand. Pin a revision to reproduce a trace. For a local directory, store your own provenance and use pre-downloaded files. Pass `--offline` and set `HF_HUB_OFFLINE=1` before launching when network isolation is required.

Run `diditsee models` to list short names. These resolve to pinned Hub revisions. A directory with the same name takes precedence, so use the full Hub ID plus a revision to bypass a local name collision. The CLI infers Transformers from `--model` or `--generate` when no backend is supplied. In Python, select the backend explicitly. SmolVLM2 requires num2words, which is included in the hf extra. Use a Transformers-native checkpoint. Checkpoint code is disabled by default. See the [Qwen4 setup and trust scope](inputs.md#experiment-log). Transformers 5.27.1 requires Python 3.11 or newer. In environments that configure a SOCKS proxy, install socksio if the Hub HTTP client requests it.

For a full local example, install the hf extra, then run `python examples/probe.py smolvlm2`. Change the alias for other families. Add `--checkpoint /path/to/snapshot` for a complete local snapshot. Output files under `probes/` use the alias name. The script replaces its prior generated files on reruns. Each command holds a single set of weights.

## vLLM processor

Use a separate environment. The adapter targets **vLLM 0.36.0** and its Python multimodal registry. It calls the processor with a predecoded video and explicit metadata, then reads the expanded prompt IDs and the processor's returned tensor values. It does not issue requests to a running server or run the vLLM generation engine.

The tested Linux x86-64 CPU wheel has its own PyTorch requirements. The following commands assume a compatible Python 3.12 system with glibc 2.39 or newer. Review the [upstream release](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) for platform details.

```bash
python -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0+cpu torchvision==0.29.2+cpu torchaudio==2.11.1+cpu torchcodec==1.0.0+cpu
python -m pip install "https://github.com/vllm-project/vllm/releases/download/v0.36.0/vllm-0.36.0%2Bcpu-cp311-abi3-manylinux_2_39_x86_64.whl" "transformers==5.27.1" .
python -m pip check
diditsee inspect examples/summit.mp4 --backend vllm --frames 8 --max-edge 384 -o vllm.html
diditsee compare hf.html vllm.html --precision normalized-bf16 --fail-on-change -o both.html
```

For local-only use, provide a local directory with complete tokenizer and processor metadata and enable the offline environment variable. vLLM has its own dependency stack. A newer release can change its registry or returned field types. Compare the supplied JSON traces without installing vLLM if you only want to explore the difference.

The Linux checks used the CPU wheel and the same processor revision in both paths. To reproduce the stored result without either model or vLLM installed, run the following from the project directory.

```bash
diditsee compare examples/precision-transformers.json examples/precision-vllm.json --precision normalized-bf16 --fail-on-change -o normalized.html
```

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No model inputs appear | Preview records the sampler only. Use `--backend transformers`. |
| CUDA runs out of memory | Reduce `--frames` and `--max-edge` or omit generation. |
| Browser opens raw text | Extract the ZIP, then open the local HTML in a JavaScript-enabled browser. |
| Cannot fit every evidence window | Increase the sample count or shorten the list of events. A window with no source PTS cannot be covered by resampling. |
| A model reports an unsupported processor | Check the alias, Transformers version and checkpoint format. Use Qwen for vLLM. |
| Still image fails validation | Drop timestamp, evidence and frame-count flags for images. |
| Inconsistent fingerprints | Check input bytes, preprocessing dimensions, model revision and dtype before diagnosing a bug. |
