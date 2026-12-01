# DEIM-RGBT

[中文说明](README.zh-CN.md)

A source release of the local DEIM-based infrared/RGB object detector. The model accepts an aligned image pair, uses a shared HGNetv2 backbone, exchanges information through a cross-modal encoder, and predicts boxes with a D-FINE decoder.

This repository contains code associated with the paper below. `DEIM-RGBT` identifies this source release. The implementation builds on [DEIM](https://github.com/ShihuaHuang95/DEIM), with local multimodal changes.

## Paper and citation

**[Toward Fast-Convergent Multimodal Object Detection With Dense Matching and Adaptive Denoising](https://doi.org/10.1109/TGRS.2026.3735523)**

Lei Hao, Chang Liu, Lina Xu, Yuxiang Zhang, Bo Du, and Yanni Dong.  
*IEEE Transactions on Geoscience and Remote Sensing*, vol. 64, pp. 5645412–5645412, 2026.  
DOI: [10.1109/TGRS.2026.3735523](https://doi.org/10.1109/TGRS.2026.3735523) · [IEEE Xplore](https://ieeexplore.ieee.org/document/11701379)

If you use this code or the associated method in your research, please cite this paper. Download the supplied [BibTeX entry](CITATION.bib); [CITATION.cff](CITATION.cff) supplies the preferred paper citation for GitHub's citation feature. The BibTeX preserves the supplied publication metadata, including its title export.

## Install

Use Python 3.10 and an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The tested PyTorch pair is `torch==2.5.1` and `torchvision==0.20.1`. Install the appropriate CPU/CUDA builds for your machine. [requirements-tested.txt](requirements-tested.txt) records exact direct dependency versions for the validation environment. The release checks use CPU; GPU training and mixed precision have not been validated in this release. See [validation details](docs/VALIDATION.md).

## Prepare paired data

Obtain each dataset from its authors and prepare the local COCO detection splits. Images, annotations, split definitions and pretrained weights are distributed separately from this code.

```text
datasets/LLVIP/
├── images/
│   ├── data_ir/train/000001.png
│   ├── data_ir/val/000002.png
│   ├── data_rgb/train/000001.png
│   └── data_rgb/val/000002.png
└── annotations/
    ├── train_ir.json
    └── val_ir.json
```

Both modalities use the same relative `file_name`, image size and box coordinate system. Infrared images are converted to three channels. Configure paths in [configs/dataset/LLVIP.yml](configs/dataset/LLVIP.yml), or set `rgb_img_folder` explicitly for each split. Read [DATASETS.md](docs/DATASETS.md) for the exact annotation and category-ID conventions.

```bash
python tools/check_dataset.py -c configs/deim_dfine/deim_LLVIP.yml
```

## Train and evaluate

Run commands from the repository root. Batch sizes in YAML are total batch sizes across all processes; they must be divisible by the number of processes. The example below overrides the inherited training batch size of 30 and validation batch size of 64 to fit a smaller run:

```bash
python train.py -c configs/deim_dfine/deim_LLVIP.yml --seed 0 \
  --output-dir outputs/llvip \
  -u train_dataloader.total_batch_size=8 val_dataloader.total_batch_size=8 \
     train_dataloader.num_workers=4 val_dataloader.num_workers=4
```

By default HGNetv2 stage-one weights are cached in `weights/hgnetv2/` and downloaded from the URL in [hgnetv2.py](engine/backbone/hgnetv2.py) when absent. For offline use, place `PPHGNetV2_B0_stage1.pth` there before training. Set `-u HGNetv2.pretrained=False` to train without this initialization; that changes the experiment protocol.

For two GPUs on one machine:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py \
  -c configs/deim_dfine/deim_LLVIP.yml --seed 0 --output-dir outputs/llvip \
  -u train_dataloader.total_batch_size=8 val_dataloader.total_batch_size=8
```

Resume with `-r outputs/llvip/last.pth`. Initialize from another model checkpoint with `-t path/to/checkpoint.pth`. The effective merged configuration is written to `outputs/llvip/effective_config.yml`.

```bash
python train.py -c configs/deim_dfine/deim_LLVIP.yml \
  --test-only -r outputs/llvip/best_stg2.pth --output-dir outputs/llvip_eval
```

Checkpoints are named `best_stg1.pth`, `best_stg2.pth` and `last.pth`; use a checkpoint that exists for your completed training stage. Reported evaluation metrics use the prepared COCO box annotations. They do not implement dataset-specific protocols such as KAIST miss rate.

## Infer an image pair

```bash
python tools/infer.py -c configs/deim_dfine/deim_LLVIP.yml \
  -r outputs/llvip/best_stg2.pth \
  --ir datasets/LLVIP/images/data_ir/val/000002.png \
  --rgb datasets/LLVIP/images/data_rgb/val/000002.png \
  --device cpu --threshold 0.4 --output-dir outputs/demo
```

The command saves `predictions.json`, `ir_detections.png` and `rgb_detections.png`. JSON boxes are absolute `xyxy` coordinates in the original image; labels follow the config's postprocessing convention. Only load checkpoints from sources you trust: full training checkpoints are loaded with PyTorch pickle support.

## Configurations

The following are cleaned copies of local experiment presets. They share the current model implementation; configuration filenames do not select historical code ablations. Their schedules are preserved, while output paths and optimizer group expressions are normalized. No accuracy claims or trained checkpoints accompany this release.

| Dataset preset | Classes | Small configuration | Other available presets |
| --- | ---: | --- | --- |
| LLVIP | 1 | [deim_LLVIP.yml](configs/deim_dfine/deim_LLVIP.yml) | `deim_LLVIP_m.yml` |
| VTUAV detection conversion | 1 | [deim_VTUAV.yml](configs/deim_dfine/deim_VTUAV.yml) | `deim_VTUAV_m.yml` |
| M3FD | 6 | [deim_M3FD.yml](configs/deim_dfine/deim_M3FD.yml) | `deim_M3FD_m.yml` |
| FLIR aligned, 3 classes | 3 | [deim_FLIR.yml](configs/deim_dfine/deim_FLIR.yml) | `deim_FLIR_m.yml` |
| KAIST COCO conversion | 1 | [deim_KAIST.yml](configs/deim_dfine/deim_KAIST.yml) | — |
| DroneVehicle | 5 | [deim_drone.yml](configs/deim_dfine/deim_drone.yml) | `deim_drone_m.yml` |
| OD local paired-data preset | 1 | [deim_OD_s.yml](configs/deim_dfine/deim_OD_s.yml) | `deim_OD_l.yml`, `deim_OD_x.yml` |

The `dfine_*.yml` files provide inherited model/schedule settings and remain dual-modal in this release. See [the code map and configuration notes](docs/CODE_GUIDE.md).

## Check and package

```bash
python tools/check_release.py
python -m unittest discover -s tests -v
python tools/package_release.py --output ../DEIM-RGBT-source.zip
```

Packaging uses an explicit source allowlist. It excludes datasets, weights, logs, editor history, credentials directories and caches; the ZIP includes a SHA-256 manifest, with an archive checksum alongside it. See [CONTRIBUTING.md](CONTRIBUTING.md) for changes and bug reports.

## Attribution

The original Apache-2.0 [LICENSE](LICENSE) is retained. See [NOTICE](NOTICE), [third-party attribution](docs/THIRD_PARTY.md) and the bundled [torchvision license](third_party/torchvision-LICENSE). Modified files carry a release notice; [CHANGES.md](docs/CHANGES.md) describes the changes. Dataset and weight terms are separate from the code license.

Please cite the associated paper above and credit the upstream DEIM, D-FINE and RT-DETR projects when using their methods.
