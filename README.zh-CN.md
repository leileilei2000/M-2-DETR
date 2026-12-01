# DEIM-RGBT

[English](README.md)

本目录是基于现有实验代码整理的红外与 RGB 双模态目标检测源码。模型以红外图像为第一路输入、RGB 图像为第二路输入，依次经过共享 HGNetv2 骨干、跨模态编码器和 D-FINE 解码器。

本目录提供下述论文的相关代码，发布目录名为 `DEIM-RGBT`。实现基于上游 [DEIM](https://github.com/ShihuaHuang95/DEIM) 修改。

## 论文与引用

**[Toward Fast-Convergent Multimodal Object Detection With Dense Matching and Adaptive Denoising](https://doi.org/10.1109/TGRS.2026.3735523)**

作者：Lei Hao、Chang Liu、Lina Xu、Yuxiang Zhang、Bo Du、Yanni Dong。  
期刊：*IEEE Transactions on Geoscience and Remote Sensing*，第 64 卷，5645412–5645412 页，2026 年。  
DOI：[10.1109/TGRS.2026.3735523](https://doi.org/10.1109/TGRS.2026.3735523) · [IEEE Xplore 论文页面](https://ieeexplore.ieee.org/document/11701379)

如果本代码或相关方法对你的研究有帮助，请引用这篇论文。完整引用见 [CITATION.bib](CITATION.bib)，GitHub 的推荐论文引用信息见 [CITATION.cff](CITATION.cff)。BibTeX 保留了所提供的出版信息及标题导出原文。

## 安装

使用 Python 3.10，新建独立环境后安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

发布验证使用 PyTorch 2.5.1、torchvision 0.20.1 和 CPU；按机器配置安装配套的 CPU/CUDA 构建。[requirements-tested.txt](requirements-tested.txt) 记录了验证环境的直接依赖版本。GPU 完整训练、AMP 和多卡训练尚未在本次整理中实测，详见 [验证范围](docs/VALIDATION.md)。

## 数据准备

从数据集作者处获取数据，按本地 COCO 检测格式准备训练/验证集。代码包不包含图像、标注、划分清单或权重。

```text
datasets/LLVIP/
├── images/data_ir/train/000001.png
├── images/data_ir/val/000002.png
├── images/data_rgb/train/000001.png
├── images/data_rgb/val/000002.png
├── annotations/train_ir.json
└── annotations/val_ir.json
```

两路图像须已配准、尺寸相同，并使用相同的相对文件名；标注共用红外图像坐标系。红外图像也转成三通道输入。默认将路径里的 `data_ir` 替换为 `data_rgb` 查找配对图像，也可以在数据配置中显式填写 `rgb_img_folder`。

数据路径在 [configs/dataset](configs/dataset) 中修改。类别 ID、框格式和自定义数据集的要求见 [DATASETS.md](docs/DATASETS.md)。开始训练前检查数据：

```bash
python tools/check_dataset.py -c configs/deim_dfine/deim_LLVIP.yml
```

## 训练与评估

在本目录运行命令。`total_batch_size` 是所有进程的总批量，须能被进程数整除。原配置继承的训练/验证总批量是 30/64，下面显式改为 8/8，便于首次运行：

```bash
python train.py -c configs/deim_dfine/deim_LLVIP.yml --seed 0 \
  --output-dir outputs/llvip \
  -u train_dataloader.total_batch_size=8 val_dataloader.total_batch_size=8 \
     train_dataloader.num_workers=4 val_dataloader.num_workers=4
```

默认从代码中已有的上游地址下载 HGNetv2 初始化权重，缓存到 `weights/hgnetv2/`。离线时可提前放置 `PPHGNetV2_B0_stage1.pth`。添加 `-u HGNetv2.pretrained=False` 可以从随机初始化开始，但会改变实验设置。

双卡启动示例：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py \
  -c configs/deim_dfine/deim_LLVIP.yml --seed 0 --output-dir outputs/llvip \
  -u train_dataloader.total_batch_size=8 val_dataloader.total_batch_size=8
```

`-r outputs/llvip/last.pth` 用于断点续训，`-t path/to/checkpoint.pth` 用于权重初始化。训练会在输出目录保存展开所有 include 和命令行覆盖后的 `effective_config.yml`。

```bash
python train.py -c configs/deim_dfine/deim_LLVIP.yml \
  --test-only -r outputs/llvip/best_stg2.pth --output-dir outputs/llvip_eval
```

根据实际训练阶段选择存在的 `best_stg1.pth`、`best_stg2.pth` 或 `last.pth`。当前评估器计算 COCO 检测指标；KAIST 等数据集的专用指标需要另行使用相应官方评测流程。

## 成对图像推理

```bash
python tools/infer.py -c configs/deim_dfine/deim_LLVIP.yml \
  -r outputs/llvip/best_stg2.pth \
  --ir datasets/LLVIP/images/data_ir/val/000002.png \
  --rgb datasets/LLVIP/images/data_rgb/val/000002.png \
  --device cpu --threshold 0.4 --output-dir outputs/demo
```

输出包含 `predictions.json` 和两路可视化结果。JSON 中的框为原图像素坐标 `xyxy`，类别编号遵循配置中的后处理规则。训练 checkpoint 使用 PyTorch pickle 机制读取，仅加载可信来源的权重。

## 配置与代码说明

保留了 LLVIP、VTUAV 检测转换、M3FD、FLIR 三类对齐数据、KAIST、DroneVehicle 和 OD 本地成对数据的配置；部分含中型/大型配置。完整对应关系见 [英文首页配置表](README.md#configurations)。

所有配置均使用当前这套双模态源码，文件名不代表历史消融模型；`dfine_*.yml` 也使用双模态模型。现有训练轮数与调度保留，但输出路径与参数分组表达式已整理，不能仅凭这些配置声明复现了历史结果。原始数据划分、实验版本和匹配权重仍需在发布实验结果时一起提供。

目录和运行链路见 [CODE_GUIDE.md](docs/CODE_GUIDE.md)，本次代码调整见 [CHANGES.md](docs/CHANGES.md)。

## 校验与打包

```bash
python tools/check_release.py
python -m unittest discover -s tests -v
python tools/package_release.py --output ../DEIM-RGBT-source.zip
```

打包脚本只收集许可清单内的源码、配置和文档，生成逐文件 SHA-256 清单及压缩包校验文件。已存在的压缩包不会被覆盖，可用 `--output` 指定新文件名。

沿用原项目的 [Apache-2.0 LICENSE](LICENSE)，保留上游版权声明，补充了 [NOTICE](NOTICE)、[第三方来源](docs/THIRD_PARTY.md) 和 [torchvision 许可证](third_party/torchvision-LICENSE)。数据与权重的许可单独适用。贡献与问题反馈要求见 [CONTRIBUTING.md](CONTRIBUTING.md)。
