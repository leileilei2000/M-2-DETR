# Release changes

This source release was prepared from the local multimodal experiment tree on 2026-12-01. `DEIM-RGBT` identifies this source release. Its associated paper is IEEE TGRS article 11701379, DOI [10.1109/TGRS.2026.3735523](https://doi.org/10.1109/TGRS.2026.3735523), by Lei Hao, Chang Liu, Lina Xu, Yuxiang Zhang, Bo Du, and Yanni Dong.

## Preserved model behavior

The current shared HGNetv2 backbone, two-stream projections and cross-modal encoder, channel shuffle, multi-scale fusion, D-FINE decoder and configured losses are retained. Original copyright/provenance docstrings and the local Apache-2.0 license are preserved. No model weights or accuracy numbers were inferred from directory names.

The release removes commented experiments and unused alternative model classes, with an AST comparison confirming that comment removal itself did not change executable code. Model parameter names remain compatible with the active local implementation; historical checkpoints from different code ablations may have different structures.

## Runtime and packaging changes

- Replaced the inherited README with English and Chinese instructions describing the actual two-input interface.
- Declared the associated IEEE TGRS paper, its six authors and publication metadata in both READMEs and NOTICE. Added the supplied BibTeX entry and a CFF preferred paper citation, and included both citation files in the source release allowlist.
- Collected only the paired detector and its dependencies. Removed unused classification, VOC, single-image backbone/deployment code and their eager imports. Removed unused Kornia imports. Training no longer depends on the copied FLOP-counter implementation, `calflops`, `transformers`, `timm` or unrelated projects.
- Added paired-image inference with strict checkpoint loading, JSON predictions and two visualizations. Inference uses the same evaluation graph as the evaluator, without optional convolution fusion. The old single-image inference/export scripts were excluded.
- Retained local paired-data presets and schedule values; normalized output folders to `outputs/<config_name>` and backbone weight caches to `weights/hgnetv2/`. Clarified backbone/norm regex groups to avoid overlapping optimizer matches. The expressions preserve intended parameter-group roles, rather than promising historical bit-for-bit training reproduction.
- Removed the mutable default mapping in YAML loading, preserved ordered include merging, added include-cycle errors and used safe YAML loading. Independent configuration loads no longer contaminate one another.
- Added explicit `rgb_img_folder` support and image-size validation, while retaining `data_ir` → `data_rgb` fallback and legacy COCO category remapping.
- Fixed standalone backbone weight loading so it does not call distributed rank functions without an initialized process group; corrected path joining/cache-file loading and propagated download failures. During a distributed job, rank zero populates a cache shared by the processes.
- Updated distributed initialization to use the local device rank and surface setup errors. Cleanup avoids an unconditional barrier when a worker fails.
- Fixed AMP device-type arguments (`cuda`/`cpu`, without the device index) and missing-category AP logging. Kept gradient/loss computation and model interfaces intact.
- Guarded EMA updates during stage transitions when EMA is disabled. `last.pth` and periodic resume checkpoints now continue to update during both training stages.
- Saved the complete effective configuration after includes and CLI overrides, with pretraining disabled when resuming/tuning. The snapshot contains no unresolved include path.
- Replaced automatic training-time FLOP profiling with parameter counts. This avoids deploying a model copy and requiring a vendored profiler during training. It does not provide FLOP/latency claims.
- Added generated-data CPU integration checks, GitHub Actions configuration, paired-dataset checks and a source allowlist with deterministic ZIP packaging and SHA-256 manifests.

See [VALIDATION.md](VALIDATION.md) for the verification performed and its limits. Original research files outside this release directory were not rewritten.
