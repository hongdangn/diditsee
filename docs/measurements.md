# Reading a trace

The central question is whether a specified event had a chance to reach a model under a recorded input pipeline. Sampling, preprocessing, and generation are separate observations.

## From media to measurements

1. Read the first video stream in decoder presentation order. Index every presentation timestamp (PTS) relative to the first frame, rounded to nanoseconds. If any PTS is missing, synthesize all times from the average frame rate and label the timeline `estimated`. Regressing timestamps or changing video dimensions are rejected.
2. Select indices. Uniform sampling uses nearest PTS on a grid from first to last frame start, with ties going to the earlier index. One requested frame targets the midpoint. Native sampling calls the installed model video processor's `sample_frames` with the source metadata. An explicit count may repeat indices or act as a cap. Qwen uses the processor defaults if you omit the count. The other video adapters request at most eight frames by default. Native refers to an explicit sampler call in this tool. Your serving stack may use a different policy. Reports count repeated slots, unique indices and skipped source frames separately.
3. Decode only the requested RGB pictures and bounded previews during a second pass through the stream. Still images use EXIF orientation. Videos use decoded pixel orientation. Container display rotation and audio are outside the trace.
4. For model backends, supply a single image or the selected RGB array, frame indices, average FPS and duration. Disable backend resampling. For the Qwen backend comparison, both adapters use a shared chat template and sampler so their processor comparison controls for the source decoder. This does not reproduce another server's file loader, scheduling or response path.
5. Count visual placeholder IDs in the final prompt and check the count against the processor layout. Invert Qwen's merge-major patch layout or read each channels-first RGB view, then undo channel normalization and rescaling. Hash the inputs before converting the reconstructed images to 8-bit JPEG previews.

For a Qwen video grid of shape `[T,H,W]` and spatial merge factor `m`, the expected placeholder count is `T × H × W / m²`. The report gives the full prompt count separately. `padding` counts repeated final video frames added to complete a temporal patch. Qwen still images use a single picture even when the processor internally replicates it.

SmolVLM2 and InternVL multiply the number of views by the processor’s image sequence length. They put the global image after local tiles. LLaVA-OneVision puts the global image first and uses its any-resolution feature count for stills. For video, each frame uses a pooled spatial lattice and the sequence includes one newline. Florence uses its configured number of image positions. Counted placeholders do not measure attention, effective information, compute or latency. A shorter token sequence can still involve more image tiles.

Imported plans accept a JSON list of 1 to 768 nondecreasing integer indices in presentation order. They can include duplicates. Neither the plan nor a supplied batch proves that another service used those inputs. When comparing different model runs with the same source, use this option to hold the selected indices constant. Different processors can still crop or normalize the frames differently.

## What is a hit?

Intervals use seconds relative to the first video frame. An event [start, end) is hit if at least one selected frame **starts** at a PTS inside that window. A frame displayed across the start of a window may have an earlier PTS and therefore miss. Tiny windows containing no source frame starts are labeled **No frame** and remain in the denominator. A repeated index counts once.

Coverage is the fraction of annotated windows hit. It is null with no events. The metric is most meaningful for localized cues. It cannot certify visibility after resizing, establish that the model attended to the cue, or prove there was no other evidence elsewhere.

**Evidence replay** uses supplied annotation windows. If all attainable events already have a hit it preserves the original plan. Otherwise, in increasing order of end time, it picks the latest frame in an uncovered interval, replacing a nearby unlocked slot and locking that slot. A locked selection can cover multiple windows. This greedy interval-stabbing rule preserves slot count and may move already sampled frames. If the budget cannot cover all attainable windows the operation fails. The replay is an oracle intervention. Do not report its performance as blind evaluation. Replacing frames may also change temporal groups and prompt timestamps.

**Event lab** starts with run A's event windows. It checks your edits against the actual indices of each saved run. The grid separately simulates endpoint-inclusive uniform sampling from 2 through min(64, frame count). These results do not modify a recorded trace or invoke the model. Save edits before closing the browser. Export JSON always returns the original trace.

## How likely is a missed event?

Let the clip length be T, and let an event of duration w start uniformly on [0, T − w]. Sort distinct sampled frame times and place boundaries at 0 and T. For each resulting gap g, the length of the interval of starts entirely missed in that gap is max(0, g − w). Sum those lengths and divide by T − w. If w = T, test the sole window [0, T). The code uses actual sample times, including variable frame rates.

Use `report.risk(window=0.25, run=0)` to get the probability and largest gap in seconds. Duplicate samples add no coverage. Uniform event start is a modeling assumption. Real events may cluster near transitions, and source frame rate itself limits coverage. This estimate uses no labels. The gray control uses the same temporal positions.

## Pixel test

With `--generate --replay blind`, the first run is unchanged and the second replaces all RGB inputs with 128 per channel at the same dimensions. Both pass through the same processor. The paired trace checks selected indices, prompt IDs, tensor dimensions and dtype, token count, grid and applicable metadata. The control is a synthetic input. It retains position, duration and the language prior, and it can be far outside the model's natural input distribution.

The greedy decoder records one row per shared-prefix decision through the first different token inclusive. For A’s chosen token y, the reported value is log₂(P(y | A, prefix) / P(y | B, prefix)). Positive values favor y under the original input. Compare probabilities of the **same** token. After a split the prefixes differ and the tool stops comparing. Only the first 128 steps are observed. The hook reads the scores it receives from Transformers during greedy generation, so generation constraints can affect them. Single-candidate and nonfinite reference steps are omitted. These probabilities are uncalibrated. The measurement is a sensitivity check, with no proof of causal grounding.

A `--max-prompt-tokens` gate checks the actual length of the expanded input IDs before loading weights for that run. It excludes output tokens and does not predict GPU memory. The HTML and JSON report any over-budget run. A standalone comparison drops pair-specific decision rows because the original baseline may no longer be present.

## Clock diagnosis

Qwen computes a timestamp per temporal group. The reference time is the midpoint of its first and last source PTS, including any temporal padding. The prompt observation is the number in the decoded `<… seconds>` segment just before the vision marker. The absolute difference is in seconds. A maximum is available only when every group has one timestamp. Rounding to tenths of a second alone can produce 50 ms of error.

The Transformers timestamp replay keeps the frame sequence fixed. With sampling disabled, it substitutes microsecond PTS values for indices and 1,000,000 for FPS in the timestamp calculation. This is a diagnostic intervention specific to the pinned processor and its index-over-FPS calculation. Check that the tensor hashes agree and inspect each prompt. The variable-rate fixture deliberately uses a misleading stream rate.

SmolVLM2 encodes whole-second MM:SS labels. Its maximum error can include both rounding and incorrect average-rate timing. A collision counts one extra **distinct reference time** assigned an existing prompt time. Repeated source positions alone do not cause collisions. InternVL encodes frame ordinals, and this LLaVA-OneVision template has no clock labels. They have no numeric drift estimate. A requested numeric drift check fails closed when times are unavailable.

## Comparing runs

Only compare matching source SHA-256 and identical normalized timestamp arrays. By default each file contributes its first run, indexed from zero. `--run-a 1` selects the second run from the first file. Overlap is Jaccard similarity between sets of source indices. The separate order check retains duplicates.

- `tensor_sha256` hashes the contiguous visual values converted to FP32. Original dtype and grid are recorded separately.
- `bf16_sha256` hashes the BF16 bit patterns after conversion to a common precision. This check can hide small differences. It does not measure semantic equivalence.
- `prompt_sha256` hashes the prompt ID array encoded as little-endian signed 64-bit integers. A collapsed prompt is for human inspection only.
- Comparing JSON traces gives metrics and prompts without image bytes. HTML carries the thumbnail data needed to view both sides.

Dense adapters additionally record an auxiliary fingerprint for applicable pixel masks and image sizes. A changed fingerprint calls for investigation. It can follow from rounding, package versions, a changed prompt or intentional resizing. It is not a model-quality score.

## Capturing an existing batch

`inspect_batch(path, inputs, processor, frame_indices=...)` reads one PyTorch batch from a supported processor. It expects one prompt, one media item, the original tensor layout, and standard normalization. Use an unpadded single-example batch and preserve all metadata including the LLaVA image sizes. This path reads the actual batch without applying the InternVL video resize adjustment. Supply original zero-based, nondecreasing source indices before final-frame padding. Keep duplicate sampled indices. For an image, omit the indices.

The caller must preserve the real index list through decoding. The processor may append an index when padding its own metadata. Copy the original list before calling the processor. An incorrect caller mapping cannot be proven wrong just from the packed tensor. If the pipeline applies custom transforms, the left picture is the original media and the right picture reconstructs the supplied batch. For a captured batch the input-size field is the original image dimensions. The tool cannot reconstruct custom model-side crops or transformations made after capture. The serialized `diditsee/1` format has new optional fields. For a tiled still, `assets.processed[run]` holds every view in tensor order and `global_view` selects the overview. A video keeps one preview per sampled position. The HTML embeds previews, while JSON carries the trace only.

## Resource bounds

Reports are intended for debugging representative clips. The decoder scans the complete stream, limited to 500,000 frames. It retains at most 768 sampling slots per run. The default preview includes up to 240 source thumbnails plus selected frames, endpoints and a representative frame per event where available. Use `--preview-limit` and `--thumb-edge` to reduce report size without changing sampled arrays. A sparse left preview labels its own nearest frame. On long clips, gallery cells without an embedded picture retain their index and time.

The built-in inspection path rejects unusually large decoded batches above an estimated 160 million pixels. `--max-edge` downsizes source pictures **before** model preprocessing and changes the experiment. Use the same setting for paired comparisons. Exact memory usage depends on processor settings and inference device. Use trusted local files and checkpoints only.


## Additional image layouts and backend precision in 0.3

The single-image inspector inverts the processor's actual layout. Gemma 4 scatters non-padding patches using their (x,y) coordinates. Muse Glimmer packs temporal copies before the color channel. GLM-5.4, Qwen4 and LFM3-VL use a compatible merge-major image layout for these checkpoints. MiniCPM-V unfolds tiles from its concatenated strip using the target sizes. Docling's global thumbnail follows its regular tiles. The tests check quadrants of a multicolor input and count the resulting image placeholders. Only use single-item, unpadded batches with this path. See [request measurements](inputs.md) for multiple images.

In [vLLM 0.36.0](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/model.py) the tested Qwen processors return uint8 pixels with normalization deferred. Those integer values and normalized float values differ. The inspector preserves the original numeric fingerprint, stores dtype separately and uses the configured fused transformation for its preview and additional normalized comparison. Given rescale factor f, mean m and standard deviation s, the conversion is (x − m/f)/(s/f) per channel. The BF16 check compares the converted values with the reference after BF16 casting. It makes no claim about a later GPU kernel. The original exact and BF16 gates remain available. Only use normalized-bf16 with two current Qwen media reports.

Operation order matters. In the bundled [beacon case](../examples/precision.html), multiplying by the rescale factor before subtracting the mean changed 1,734 out of 516,096 BF16 values relative to Transformers. The maximum absolute FP32 error was about 1.19 × 10⁻⁷. Repeating the processor's fused operation order produced identical FP32 values. The [Transformers preprocessing source](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/image_processing_backends.py) documents the fused mean and standard deviation. Reproduce using `python examples/precision.py` in the vLLM environment.
