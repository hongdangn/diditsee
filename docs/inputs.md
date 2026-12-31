# Request traces and training audits

## Experiment log

The table comes from [matrix.json](../examples/matrix.json). The experiment used Transformers 5.27.1 and official processor or tokenizer files at [pinned revisions](../src/diditsee/catalog.py). A tested text encoder can render a conversation even when the associated model is a document specialist. These measurements concern input processing.

| Alias | Snapshot | Agent IDs | Tool delta | Two-page IDs | Image slots | Weights exercised in 0.3 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `qwen4` | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) | 281 | 148 | 985 | 950 | No |
| `muse` | [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) | 791 | 513 | 1341 | 1176 | No |
| `glm` | [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4/tree/76230bee7e48092fc83695c3eace8090793b94c8) | 237 | 147 | 1301 | 1276 | No |
| `gemma4` | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) | 161 | 50 | 554 | 532 | No |
| `minicpm` | [openbmb/MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B/tree/ad9bf379feb71204c888b22923d63322452407f9) | 386 | 258 | 681 | 630 | Yes |
| `lfm3vl` | [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B/tree/507bf647f534a8b6a0b1b5bc2a9c54de9fa62095) | 169 | 56 | 974 | 950 | Yes |
| `docling` | [ibm-granite/granite-docling-v2-2b](https://huggingface.co/ibm-granite/granite-docling-v2-2b/tree/1188de9c73d1944d15bbd03ea8691fffe9d1ac09) | 83 | 0 | 6733 | 6656 | No |
| `sico` | [microsoft/Sico-GUI-0.8B](https://huggingface.co/microsoft/Sico-GUI-0.8B/tree/47fd0a531fb595765c3aac35f39eda6fa68201db) | 382 | 258 | 975 | 950 | Yes |
| `deepseek` | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) | 403 | 265 | — | — | No |
| `granite` | [ibm-granite/granite-4.2-3b](https://huggingface.co/ibm-granite/granite-4.2-3b/tree/4e9c275e232f10211ec88644d106a1f6a1b60e06) | 384 | 260 | — | — | No |
| `lfm3` | [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/7cc1515f8f952461f4b2a4da1ffdeb4df4e4727a) | 169 | 56 | — | — | Yes |

**Agent IDs** counts the entire [conversation](../examples/inputs/agent.json), including the native generation suffix. **Tool delta** is the change in length when a declaration is supplied, holding the history fixed. A zero delta alone does not imply equal sequences. DidItSee compares actual IDs too. Granite Docling had a zero delta and identical IDs. This is useful when choosing a template for agents. Docling specializes in document conversion.

**Two-page IDs** uses the [inspection slips](../examples/inputs/shipments.pdf) at 800 × 600 pixels per page. The question was “What is the disposition of the first shipment?” Image slots count occurrences of the processor's image token ID. Separators and framing tokens can add overhead. Sequence lengths are not comparable measures of quality, latency or VRAM use across architectures.

**Order intervention.** Reversing the pages preserved every prompt ID on all eight visual processors while changing the pixel tensor. The remaining fields matched within each pair. This is expected with equal-size pages and tells us why a token-only test misses a real change in the input. The [recorded Sico-GUI run](../examples/order.json) appends “Answer HOLD or CLEARED only.” to the question, accounting for the extra eight IDs. Both orders have 983 IDs. The two greedy outputs are HOLD and CLEARED, respectively. Both are correct. The larger matrix uses the shorter question. This single experiment cannot justify a model ranking or a claim about caching bugs.

Reproduce any subset with the hf and pdf extras. This command creates a new directory and saves HTML plus machine-readable measurements. It downloads public processor files on the first run.

```bash
python examples/study.py gemma4 muse glm minicpm lfm3vl docling sico deepseek granite lfm3 -o study
python examples/study.py sico --generate -o with-weights
```

For Qwen4, install the qwen4 extra alongside hf and pdf. Review the [pinned checkpoint Python](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8). Run `python examples/study.py qwen4 --trust-remote-code -o qwen-study` only if you accept that code. The flag permits processor and tokenizer Python from that exact Hub snapshot or an explicitly selected local folder. Leave it off for other aliases. To supply your own trusted snapshots to the study, use `--local /path/to/snapshots` with one folder per alias. Ensure local files match the recorded revisions. A local path itself cannot prove provenance.

## Feed your application into the debugger

The trace command accepts UTF-8 text or Markdown as one user turn. JSON may be a list of messages or an object with messages and an optional list of function tools. Messages can contain text and ordered local images. Text-only model aliases concatenate consecutive text blocks. Use relative paths inside the request's directory. Remote URLs and data URLs are rejected.

```json
{
  "messages": [
    {"role": "system", "content": "Answer using the receipts."},
    {"role": "user", "content": [
      {"type":"image", "path":"before.png"},
      {"type":"image_url", "image_url":{"url":"after.png"}},
      {"type":"text", "text":"Which row changed?"}
    ]}
  ]
}
```

PDF input renders each selected page as RGB at up to 144 DPI with a 1,280-pixel maximum side. No OCR or text extraction is implied. `--pages 2,1` controls the order. Requests are limited to 16 media items and 32 million total source pixels. Large inputs can still exhaust memory in the processor. Use trusted files. The question flag applies to standalone media and PDFs. JSON supplies its own history.

```bash
diditsee trace examples/inputs/agent.json --model deepseek --json baseline.json -o baseline.html
diditsee trace examples/inputs/agent.json --model deepseek --no-generation-prompt --json candidate.json -o candidate.html
diditsee diff baseline.json candidate.json --fail-on-change -o audit-diff.html
```

The last command intentionally changes the model input. You can also use `trace a.json --against b.json --model gemma4`. Keep the tokenizer and its revision fixed for a meaningful common-prefix comparison. Diff compares the complete ID sequence and, for all other dense inputs, field names, dtype, shape and byte hashes. It does not compare answers. JSON exports contain prompt text, token IDs, filenames and hashes. HTML adds JPEG previews of the source. Do not share either file until reviewed.

For other frameworks, capture the actual input after preprocessing. Supply one sequence, using a mapping of numeric arrays or dense PyTorch tensors. No registered alias is needed. The optional tokenizer enables text decoding. Without it the ID stream remains available. The optional image token ID enables counting placeholders.

```python
from diditsee import capture_inputs, context_report, save_diagnostic

before = capture_inputs(first_batch, tokenizer=tokenizer, model="my-model")
after = capture_inputs(second_batch, tokenizer=tokenizer, model="my-model")
save_diagnostic(context_report(before, after), "input-change.html")
```

Use `inspect_batch` for reconstructed single-item views. For `trace`, the observed fields are the processor's returned tensors. Runtime casts, engine-side truncation and model internals may differ. `--generate` loads pretrained weights and greedily decodes from the actual prepared batch. LFM3-VL requires a floating pixel cast to the checkpoint dtype in our CPU environment. The trace records it as `pixel_cast` and the fingerprints remain at the processor boundary. Model text may contain reasoning delimiters. The tool never executes model-generated tool calls.

## Context checks

`--context 372 --reserve 64` leaves 308 prompt slots. The default removes tokens on the right. `--truncate left` simulates removing the oldest IDs. This slices the recorded sequence only for analysis. Actual serving policies may reject the request or drop whole turns instead. The debugger skips generation if either the simulated prompt limit or the total prompt plus requested output limit would be exceeded. It never sends a cut visual block to a model.

`--require` searches the exact decoded string, including control tokens. Repeated anchors are satisfied by one retained occurrence. Normalization, escaping and historical references can affect matches. The tool intervention passes the original chat through the native encoder again without declarations. Dynamic template fields may also change between calls. Inspect both runs if the template reads the current time.

## Audit causal language-model training

Pass a JSONL file with one post-collation example per line. The first row below contains a valid answer span. The second has no usable labels.

```jsonl
{"input_ids":[1,11,12,13,2,0],"attention_mask":[1,1,1,1,1,0],"labels":[-100,-100,-100,13,2,-100],"expected_mask":[0,0,0,1,1,0]}
{"input_ids":[1,11,12],"labels":[-100,-100,-100]}
```

```python
from diditsee import audit_batch

for i, stats in enumerate(audit_batch(collated_batch)):
    if stats["issues"]:
        print(i, stats["issues"])
```

Inputs and labels are aligned **before** the causal shift. Each eligible target needs an attended current and preceding position and a label different from the ignore index, default −100. A mismatched ID remains a loss-bearing position and is flagged separately. An optional trusted `expected_mask` identifies where supervision belongs. Without it, the tool cannot infer assistant boundaries. `--visual-id` may be repeated to check known placeholder IDs.

All rows are scanned. HTML and JSON retain up to `--limit` examples, flagged first, with the first 512 IDs per saved row and the first index of each issue. Counts cover the complete file. This check assumes decoder-only, unshifted labels and a 1D binary attention mask per row. It does not validate packed attention boundaries, encoder-decoder objectives, custom shifts or actual loss computation.
