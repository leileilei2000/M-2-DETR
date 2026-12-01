# Code map

| Location | Responsibility |
| --- | --- |
| `train.py` | CLI overrides, distributed setup, effective config snapshot, train/evaluate selection |
| `engine/core` | YAML includes, object registration and model/data/optimizer construction |
| `engine/backbone/hgnetv2.py` | Shared backbone applied separately to infrared and RGB inputs |
| `engine/deim/hybrid_encoder.py` | Per-stream projections, cross attention, channel shuffle and FPN/PAN feature fusion |
| `engine/deim/dfine_decoder.py` | Detection queries, denoising and distribution-based box decoding |
| `engine/deim/deim_criterion.py` | Matching and configured detection losses |
| `engine/deim/postprocessor.py` | Box rescaling, query filtering and output label conventions |
| `engine/data` | Paired COCO loading, joint transforms, Mosaic and MixUp, batch collation |
| `engine/solver` | Epoch loop, checkpoint state and COCO evaluation |
| `tools/infer.py` | Two-image inference, JSON output and visualizations |
| `tools/check_dataset.py` | Paired-data and annotation validation |
| `tools/check_release.py`, `tools/package_release.py` | Source allowlist, consistency checks and reproducible ZIP |

The forward interface is `model(infrared, rgb, targets=None)`. Both image tensors have shape `[batch, 3, height, width]`. Training targets contain normalized `cxcywh` boxes and zero-based internal labels; the loader/transforms prepare those from COCO annotations. Postprocessing receives original sizes in **width, height** order.

The shared backbone returns two lists of features. The encoder projects each stream independently. In the active attention implementation, the current stream supplies query and value, while the other stream supplies key. Both directions are evaluated before multi-scale fusion. Parameter names and the active model graph are preserved from the local code; comments and unreachable alternative classes were removed from the release copy.

## Configuration layering

`deim_LLVIP.yml` includes `dfine_LLVIP.yml` and `base/deim.yml`. The former supplies the dataset, runtime, general loader/optimizer and model defaults; the latter supplies DEIM augmentation and loss settings. The final dataset-specific file overrides schedules and optimizer settings. Includes merge from left to right, then the including file and CLI overrides take precedence.

The project retains upstream field spellings: `epoches` and `lrsheduler` are intentional configuration keys. `train_dataloader.total_batch_size` and `val_dataloader.total_batch_size` are global totals, divided across processes. Changing `eval_spatial_size` also requires matching resize/collation settings; do not change the inference resize alone because position encodings and decoder anchors use the configured evaluation shape.

`HGNetv2.pretrained` refers to backbone initialization, not a trained paired detector. Resume/tuning and inference disable that initialization before constructing the model. A model checkpoint must match the chosen backbone, encoder and decoder configuration.

The configuration names originate in local experiments. Suffixes and output-folder names do not implement ablations by themselves. Only the active shared-backbone/cross-modal-encoder architecture is included, together with its size presets; generic single-image RT-DETR backbones and inherited deployment scripts were excluded because their interfaces do not match this detector.
