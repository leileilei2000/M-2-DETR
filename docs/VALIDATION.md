# Release validation

Validation was performed on generated image pairs on Linux with Python 3.10.0, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121 and faster-coco-eval 1.6.5. Execution used CPU. [requirements-tested.txt](../requirements-tested.txt) records the direct dependency versions without a machine-specific PyTorch build suffix. Backbone pretraining is disabled, so the checks need neither downloads nor a dataset.

```bash
python tools/check_release.py
python -m unittest discover -s tests -v
```

Recorded result on 2026-12-01: **7 tests passed** in 41.2 seconds. Following the publication-metadata update, source validation passed for **113 files**, including 56 Python files, 41 YAML files and one CFF citation file. The BibTeX and CFF authors, title, DOI, year, volume and page fields were checked for consistency. ZIP integrity, all per-file SHA-256 hashes, source-file coverage, artifact exclusions and the archive checksum were also verified. The publication update changes documentation, citation metadata and the packaging allowlist; model and training code are unchanged.

The seven integration checks cover:

- Independent YAML configuration loading and include-cycle errors.
- Disjoint optimizer groups for all 28 model configuration files, checked against the small model's named parameters.
- Pair loading, explicit RGB roots, empty targets and missing-pair errors.
- Synchronized horizontal flips, resizing and normalized box coordinates on nonuniform generated images.
- Local pretrained-weight caches without a trailing path separator, and propagated offline download failures.
- Real paired-model loss/backward passes, finite gradients, convolution-fusion feature consistency, decoder conversion on identical features, checkpoint loading and JSON/image outputs.
- Dataset validation, two training epochs across the stage transition with EMA disabled, second-stage `last.pth` saving, checkpoint evaluation and paired inference through the actual command-line entry points.

The tests use 128 × 128 model inputs for CPU speed; they do not establish accuracy. For an untrained model, tiny convolution-fusion differences can reorder nearly tied proposal scores. Conversion is therefore checked before proposal ranking and with identical decoder features. The inference tool uses the normal evaluation graph, matching the evaluator.

Separately, the release small model was compared with the original local backbone/encoder/forward implementation using identical weights and random paired inputs. All 826 state-dictionary keys matched strictly. `pred_logits` (`1 × 300 × 1`) and `pred_boxes` (`1 × 300 × 4`) were bitwise equal for that CPU check. This comparison concerns the current local small-model graph, not historical ablations or unavailable checkpoints.

The source validator checks Python syntax, YAML parsing/include targets, local Markdown links, required distribution files, oversized source files and selected private-path/token patterns. Its source allowlist excludes data, weights, logs, caches and credential directories. Pattern checks are limited to the included files and do not constitute an audit of external artifacts or repository history.

GitHub Actions is configured to repeat the source and CPU checks after the directory becomes a repository. The hosted workflow itself has not been executed during local preparation.

This release does not claim a full GPU training run, AMP/multi-GPU validation, dataset-specific metric reproduction, inference latency or FLOP measurements. Real-data accuracy requires the original conversion/splits, matching training protocol and checkpoint, which are not included.
