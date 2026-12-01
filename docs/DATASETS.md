# Paired data contract / 双模态数据约定

## Files and coordinates

`CocoDetection` loads the infrared image first, then the RGB image with the same COCO `file_name`. Both are converted to RGB (three channels) and share one target dictionary. Pair registration is a data-preparation step; the loader checks equal dimensions but cannot determine whether the contents are geometrically aligned.

Default image folders contain `data_ir`, which is replaced by `data_rgb` for the visible stream. For another layout, set both roots explicitly in each split:

```yaml
train_dataloader:
  dataset:
    img_folder: ./datasets/custom/infrared/train
    rgb_img_folder: ./datasets/custom/visible/train
    ann_file: ./datasets/custom/annotations/train.json
val_dataloader:
  dataset:
    img_folder: ./datasets/custom/infrared/val
    rgb_img_folder: ./datasets/custom/visible/val
    ann_file: ./datasets/custom/annotations/val.json
```

Paths are resolved relative to the working directory, so launch commands from the repository root. The annotation `file_name` is relative to each image root. Subdirectories are allowed.

COCO boxes use `[x, y, width, height]` in original infrared image pixels. Supply unique image/annotation IDs, `category_id`, `bbox`, `area`, and image `width`/`height`; `iscrowd` defaults to zero in the loader. Empty annotations are supported. A minimal **custom zero-based-category** example is:

```json
{
  "info": {},
  "images": [{"id": 1, "file_name": "000001.png", "width": 640, "height": 512}],
  "annotations": [{"id": 1, "image_id": 1, "category_id": 0,
                   "bbox": [20, 30, 80, 100], "area": 8000, "iscrowd": 0}],
  "categories": [{"id": 0, "name": "object"}]
}
```

## Category IDs

The shipped dataset presets preserve `remap_mscoco_category: True` from the experiments. For their small class counts, category IDs `1..K` map to training labels `0..K-1`, and the evaluator maps predictions back to the original IDs. This is the MS COCO lookup table, **not** a generic arbitrary-category remapper.

For a new dataset, use `remap_mscoco_category: False` and contiguous category IDs `0..num_classes-1` in both annotation files. With that setting, training and output category IDs are identical. Noncontiguous IDs must be converted consistently in both splits before training.

The example JSON above requires:

```yaml
num_classes: 1
remap_mscoco_category: False
```

These requirements are checked by `tools/check_dataset.py`. It checks all annotations and by default opens every pair. `--limit 100` opens only the first 100 pairs per split, while still checking annotation/category references. Checks do not verify split leakage or compare files against official dataset splits.

## Splits and evaluation

The paths in each dataset YAML describe the local prepared detection split. In particular, VTUAV is a detection conversion, FLIR uses an aligned three-class variant, and OD refers to the local `ODinMJ` layout. This source release does not define those conversions or distribute the original split lists. `val_dataloader` is the evaluation split and may point to a directory named `test` in a preset; verify the dataset YAML before reporting results.

Record the annotation-file checksums, category list, conversion procedure, split membership, input resolution, preprocessing and matching checkpoint alongside any published score. No automatic random split or training/validation merge is performed by this code.

The included evaluator reports COCO box AP/AR. KAIST miss rate, VTUAV tracking metrics and other dataset-specific evaluation protocols are outside this evaluator.

## 中文要点

- 两路图像须已配准、尺寸一致，`file_name` 在各自图像根目录下的相对路径一致。
- 标注使用原始红外图像上的 COCO `xywh` 像素坐标；训练增强同步处理两路输入。
- 现有预设保留 `remap_mscoco_category: True`，类别从 1 开始；自定义数据建议设置为 `False`，并将类别统一转换为从 0 开始的连续编号。
- 发布的源码不含数据、标注转换脚本或划分清单，不能据此确定与历史实验相同的数据划分。
- 提交实验结果时应附带标注校验值、划分说明、完整生效配置和匹配权重。
