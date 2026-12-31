# Where multimodal pipelines lose evidence

**Field notes · 31 December 2026**

This survey covers public repositories, open-weight checkpoints and maintainers' issue trackers. Licenses vary. The observations below motivate checks you can run locally. Issue reports describe particular configurations and may already have fixes.

## What is attracting developers?

The [GitHub Weekly Trending tracker](https://github.com/YunhaoDou/github-weekly-trending) reported these weekly gains in its 31 December snapshot at 05:35 UTC. The table is a selection from that rolling third-party list. Weekly gains are approximate, and the live table changes.

| Project | Weekly stars gained | Practical implication |
| --- | ---: | --- |
| [NVIDIA/NOCA](https://github.com/NVIDIA/NOCA) | 4,788 | Computer-use agents pass sequences of screenshots. Two consecutive screens often have identical dimensions. |
| [OpenDataLab/MinerU](https://github.com/opendatalab/MinerU) | 3,770 | Document pipelines must preserve page order and retain the pages that hold an answer. |
| [google-gemini/demolab](https://github.com/google-gemini/demolab) | 3,561 | Sharing reproducible prompts is useful. Exact preprocessing and pinned versions make a demonstration easier to reproduce. |

Star velocity is a discovery signal. We used concrete issues and controlled experiments to select features.

## Failures worth testing

| Area | Public evidence | A local test | What still requires separate evidence |
| --- | --- | --- | --- |
| Training | [TRL #6668](https://github.com/huggingface/trl/issues/6668) discusses misleading losses when a batch is fully masked. [SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) describes template-dependent assistant masking. | Inspect post-collation labels for missed targets, unexpected targets, padding and empty rows after the causal shift. | Loss normalization, sequence packing boundaries, gradient flow and distributed reduction. |
| Serving | [vLLM #60044](https://github.com/vllm-project/vllm/issues/60044) describes how difficult it is to attribute short cache hits. | A first-ID difference localizes where reuse based on token identity becomes impossible. Check image tensors separately. | Actual cache hits depend on runtime cache keys, eviction, block boundaries and other state. |
| Multimodal inference | [SGLang's Q4 plan](https://github.com/sgl-project/sglang/issues/43314) highlights cross-device preprocessing, cache false hits and alignment. | Compare raw hashes, tensor dimensions and normalized Qwen values across local backends. | A difference at the processor boundary alone cannot establish a model defect. |
| Evaluation | [lm-evaluation-harness #4791](https://github.com/EleutherAI/lm-evaluation-harness/issues/4791) reports an example-selection cache key omitting sampling state. | Capture the evaluation request after selecting examples. Compare the IDs and ordered media against a saved run. | A matching prompt cannot validate an entire benchmark, its scoring code or its sampling methodology. |
| Tools | [Qwen4's processor](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/processing_qwen4.py) uses a Python chat encoder. [Granite Docling v2](https://huggingface.co/ibm-granite/granite-docling-v2-2b) specializes in document conversion. | Run the native encoder with and without the tool list, holding history fixed. Check for required strings after a simulated context cut. | A name in history cannot establish that the schema survived or the model will call it correctly. |

## Release choices

We tested native, pinned processors on a shared two-page input and text/tool conversations. The [model table](inputs.md) links the checkpoints and gives measurements. December models include Qwen4, Muse Glimmer 1.5, GLM-5.4 and DeepSeek-V4.1-Flash-1214. We also included smaller specialists so that CPU users can run real inference. A useful generalization is to capture tensors passed by your own application, including those of other models, without waiting for a new adapter.

[MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) includes streaming audio and video. Validating its stream timing, turn boundaries and audio chunks requires different measurements. This release covers the separately tested MiniCPM-V 4.7 vision path. The DeepSeek alias covers the text encoder only. Checkpoints that require remote code remain opt-in. The [Transformers v5.27.1](https://github.com/huggingface/transformers/releases/tag/v5.27.1) and [vLLM v0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) releases were checked on the survey date.

## How to use this as a regression test

Start with two runs from the same checkpoint. Vary one input at a time. Compare exact IDs, tool presence, tensor metadata and hashes. If they change, inspect the earliest changed value and ask whether the change was intended. For a claim about model behavior, repeat the intervention with weights on held-out examples and publish the prompt, sampling policy, seed, denominators and failure cases. The supplied two-page example is a demonstration of input identity, not a ranking.
