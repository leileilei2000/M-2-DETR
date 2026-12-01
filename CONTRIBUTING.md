# Contributing

Use the environment and commands in [README.md](README.md). Keep a change focused and explain its effect on paired inputs, annotations and configuration compatibility. Preserve existing copyright and license notices; describe modified third-party code in [docs/CHANGES.md](docs/CHANGES.md).

Before submitting a change, run:

```bash
python tools/check_release.py
python -m unittest discover -s tests -v
```

For a bug report, include the configuration filename, relevant CLI overrides, Python/PyTorch/torchvision versions, CPU/GPU model, traceback and a minimal reproduction. Exclude private paths, access credentials, dataset files and checkpoint contents. Include annotation structure or a generated image-pair example when the issue concerns data loading.

For an experiment result, include the matching code version, effective configuration, dataset split and annotation checksums, checkpoint, metric definition and evaluation command. Clearly distinguish the prepared COCO detection splits from a dataset's official evaluation protocol.
