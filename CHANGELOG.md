# Changelog

## 0.3.0 · 2026-12-31

- Added request traces, context and tool checks, ordered local media, PDF page selection, first-difference reports and CI gates. Added generic tensor capture and post-collation supervision audits.
- Added 11 pinned aliases, eight still-image reconstruction paths including Sico-GUI through the Qwen layout, and an opt-in Qwen4 encoder. Preserved all six original aliases and saved reports.
- Updated the HF extra to Transformers 5.27.1 and tested the optional vLLM processor with 0.36.0. The new normalized-bf16 comparison accounts for Qwen's deferred normalization while retaining raw differences.
- Added a reproducible two-page order experiment, an eleven-checkpoint study, tool and label demos, a source-linked ecosystem survey, and CPU verification notes.

## 0.2.0

- Added Transformers support for SmolVLM2, InternVL3.5, LLaVA-OneVision and Florence-2, including capture of single-example PyTorch inputs. Run `diditsee models` for the pinned aliases.
- Added the Pixel test for original versus gray inputs. Reports include next-token probability changes through the first divergent greedy choice.
- Added ordered tile inspection, timestamp collision warnings, a prompt budget, and annotation-free temporal miss risk.
- Added `--indices` and `frame_indices=` for frame plans exported by external systems.
- Added an explicit InternVL video resize adjustment for the tested 384/448/256 configuration. Captured batches remain unchanged.
- Added a local example gallery, per-model traces and a standalone InternVL reproducer.
- Existing `diditsee/1` files remain readable. The new fields are optional. The base dependencies are unchanged. The hf extra now includes num2words. The CLI selects Transformers if `--model` or `--generate` is given without an explicit backend. The default Python backend is still preview.

## 0.1.0

- Initial release with an offline video and image inspector, Qwen processor adapters, time and evidence replay, Event lab, dataset audits, JSON export and cross-backend checks.
