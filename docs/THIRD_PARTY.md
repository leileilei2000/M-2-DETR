# Source attribution

The local `LICENSE` was copied without changes. Existing copyright and source-attribution docstrings remain in the Python files. Modified Python/configuration files identify the release cleanup and point to [CHANGES.md](CHANGES.md).

| Upstream source | Code relationship | License source |
| --- | --- | --- |
| [DEIM](https://github.com/ShihuaHuang95/DEIM) | Framework, matching/loss machinery, decoder and training code | [Apache-2.0](https://github.com/ShihuaHuang95/DEIM/blob/main/LICENSE) |
| [D-FINE](https://github.com/Peterande/D-FINE) | Model components, solver, EMA and augmentation ancestry | [Apache-2.0](https://github.com/Peterande/D-FINE/blob/master/LICENSE) |
| [RT-DETR](https://github.com/lyuwenyu/RT-DETR) | Configuration/registration, data utilities and shared model components | [Apache-2.0](https://github.com/lyuwenyu/RT-DETR/blob/main/LICENSE) |
| [DETR](https://github.com/facebookresearch/detr) | Box/matching/distributed evaluation utility ancestry | [Apache-2.0](https://github.com/facebookresearch/detr/blob/main/LICENSE) |
| [torchvision](https://github.com/pytorch/vision) | Detection dataset/evaluation utilities and related helpers credited in file headers | [BSD 3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE); [bundled text](../third_party/torchvision-LICENSE) |
| [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection) | HGNetv2 implementation ancestry identified by its source header | [Apache-2.0](https://github.com/PaddlePaddle/PaddleDetection/blob/develop/LICENSE) |

The torchvision license text was copied from the installed torchvision 0.20.1 distribution. Upstream license links were checked during release preparation on 2026-12-01. The current upstream DEIM license includes an INTELLINDUST copyright notice, which is additionally preserved in [NOTICE](../NOTICE); the local license file is left intact.

The original upstream commit cannot be established from this working copy because usable Git metadata is unavailable. This release identifies its local files and archive contents using SHA-256 checksums rather than claiming a specific upstream revision.

Python dependencies are installed separately under their respective licenses. Dataset images, annotations, pretrained weights, local experiment logs and unrelated project assets are excluded. Their terms are not changed by the code's Apache-2.0 license.
