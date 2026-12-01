# Modified for the DEIM-RGBT release; see docs/CHANGES.md.
"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 D-FINE authors. All Rights Reserved.
"""

import torch
import torch.utils.data as data
import torch.nn.functional as F
from torchvision.transforms import functional as TF

from torch.utils.data import default_collate

import torchvision
import torchvision.transforms as T
import torchvision.transforms.v2 as VT
from torchvision.transforms.v2 import functional as VF, InterpolationMode

import random
from functools import partial

from ..core import register
torchvision.disable_beta_transforms_warning()
from copy import deepcopy
from PIL import Image, ImageDraw
import os

import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    'DataLoader',
    'BaseCollateFunction',
    'BatchImageCollateFunction',
    'batch_image_collate_fn'
]


@register()
class DataLoader(data.DataLoader):
    __inject__ = ['dataset', 'collate_fn']

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + "("
        for n in ['dataset', 'batch_size', 'num_workers', 'drop_last', 'collate_fn']:
            format_string += "\n"
            format_string += "    {0}: {1}".format(n, getattr(self, n))
        format_string += "\n)"
        return format_string

    def set_epoch(self, epoch):
        self._epoch = epoch
        self.dataset.set_epoch(epoch)
        self.collate_fn.set_epoch(epoch)

    @property
    def epoch(self):
        return self._epoch if hasattr(self, '_epoch') else -1

    @property
    def shuffle(self):
        return self._shuffle

    @shuffle.setter
    def shuffle(self, shuffle):
        assert isinstance(shuffle, bool), 'shuffle must be a boolean'
        self._shuffle = shuffle


@register()
def batch_image_collate_fn(items):
    """only batch image
    """

    return torch.cat([x[0][None] for x in items], dim=0), torch.cat([x[1][None] for x in items], dim=0), [x[2] for x in items]


class BaseCollateFunction(object):
    def set_epoch(self, epoch):
        self._epoch = epoch

    @property
    def epoch(self):
        return self._epoch if hasattr(self, '_epoch') else -1

    def __call__(self, items):
        raise NotImplementedError('')


def generate_scales(base_size, base_size_repeat):
    scale_repeat = (base_size - int(base_size * 0.75 / 32) * 32) // 32
    scales = [int(base_size * 0.75 / 32) * 32 + i * 32 for i in range(scale_repeat)]
    scales += [base_size] * base_size_repeat
    scales += [int(base_size * 1.25 / 32) * 32 - i * 32 for i in range(scale_repeat)]
    return scales


@register()
class BatchImageCollateFunction(BaseCollateFunction):
    def __init__(
        self,
        stop_epoch=None,
        ema_restart_decay=0.9999,
        base_size=640,
        base_size_repeat=None,
        mixup_prob=0.0,
        mixup_epochs=[0, 0],
        data_vis=False,
        vis_save='./vis_dataset/'
    ) -> None:
        super().__init__()
        self.base_size = base_size
        self.scales = generate_scales(base_size, base_size_repeat) if base_size_repeat is not None else None
        self.stop_epoch = stop_epoch if stop_epoch is not None else 100000000
        self.ema_restart_decay = ema_restart_decay

        self.mixup_prob, self.mixup_epochs = mixup_prob, mixup_epochs
        if self.mixup_prob > 0:
            self.data_vis, self.vis_save = data_vis, vis_save
            os.makedirs(self.vis_save, exist_ok=True) if self.data_vis else None
            print("     ### Using MixUp with Prob@{} in {} epochs ### ".format(self.mixup_prob, self.mixup_epochs))
        if stop_epoch is not None:
            print("     ### Multi-scale Training until {} epochs ### ".format(self.stop_epoch))
            print("     ### Multi-scales@ {} ###        ".format(self.scales))
        self.print_info_flag = True


        self.global_step = 0

    def apply_mixup(self, images, images1, targets):
        """
        双模态 Mixup 增强
        """
        images_ir, images_rgb = images, images1


        if self.epoch == self.mixup_epochs[-1] and self.print_info_flag:
            print(f"关闭 Mixup @ {self.epoch}")
            self.print_info_flag = False

        if random.random() < self.mixup_prob and self.mixup_epochs[0] <= self.epoch < self.mixup_epochs[-1]:
            beta = round(random.uniform(0.45, 0.55), 6)


            images_ir = images_ir.roll(1, 0).mul_(1 - beta).add_(images_ir.mul(beta))
            images_rgb = images_rgb.roll(1, 0).mul_(1 - beta).add_(images_rgb.mul(beta))


            shifted_targets = targets[-1:] + targets[:-1]
            updated_targets = deepcopy(targets)
            for i in range(len(targets)):

                updated_targets[i]['boxes'] = torch.cat([targets[i]['boxes'], shifted_targets[i]['boxes']], dim=0)
                updated_targets[i]['labels'] = torch.cat([targets[i]['labels'], shifted_targets[i]['labels']], dim=0)
                updated_targets[i]['area'] = torch.cat([targets[i]['area'], shifted_targets[i]['area']], dim=0)


                updated_targets[i]['mixup'] = torch.tensor(
                    [beta] * len(targets[i]['labels']) + [1.0 - beta] * len(shifted_targets[i]['labels']),
                    dtype=torch.float32
                    )
            targets = updated_targets


            if self.data_vis:
                self._save_mixup_visualization(images_ir, images_rgb, updated_targets)

        return images_ir, images_rgb, targets

    def apply_cutmix(self, images, images1, targets):
        """
        双模态 CutMix 增强（与 apply_mixup 保持相同代码风格）
        """
        images_ir, images_rgb = images, images1


        if self.epoch == self.mixup_epochs[-1] and self.print_info_flag:
            print(f"关闭 CutMix @ {self.epoch}")
            self.print_info_flag = False

        if random.random() < self.mixup_prob and self.mixup_epochs[0] <= self.epoch < self.mixup_epochs[-1]:
            B, C, H, W = images_ir.shape


            shuffled_ir = images_ir.roll(1, 0)
            shuffled_rgb = images_rgb.roll(1, 0)
            shifted_targets = targets[-1:] + targets[:-1]


            beta = round(random.uniform(0.45, 0.55), 6)
            cut_rat = np.sqrt(1. - beta)
            cut_w = int(W * cut_rat)
            cut_h = int(H * cut_rat)


            cx = np.random.randint(W)
            cy = np.random.randint(H)


            x1 = np.clip(cx - cut_w // 2, 0, W)
            y1 = np.clip(cy - cut_h // 2, 0, H)
            x2 = np.clip(cx + cut_w // 2, 0, W)
            y2 = np.clip(cy + cut_h // 2, 0, H)


            images_ir[:, :, y1:y2, x1:x2] = shuffled_ir[:, :, y1:y2, x1:x2]
            images_rgb[:, :, y1:y2, x1:x2] = shuffled_rgb[:, :, y1:y2, x1:x2]


            updated_targets = deepcopy(targets)
            for i in range(B):
                orig = targets[i]
                mix  = shifted_targets[i]

                new_boxes, new_labels, new_area, new_mix = [], [], [], []


                new_boxes.append(orig['boxes'])
                new_labels.append(orig['labels'])
                new_area.append(orig['area'])
                new_mix.append(torch.full((len(orig['labels']),), 1.0))


                keep_idx = []
                for j, b in enumerate(mix['boxes']):
                    x_min, y_min, x_max, y_max = b.tolist()
                    if x_min >= x1 and y_min >= y1 and x_max <= x2 and y_max <= y2:
                        keep_idx.append(j)

                if keep_idx:
                    new_boxes.append(mix['boxes'][keep_idx])
                    new_labels.append(mix['labels'][keep_idx])
                    new_area.append(mix['area'][keep_idx])
                    new_mix.append(torch.full((len(keep_idx),), 1.0 - beta))


                updated_targets[i]['boxes'] = torch.cat(new_boxes, dim=0) if new_boxes else torch.zeros((0,4))
                updated_targets[i]['labels'] = torch.cat(new_labels, dim=0) if new_labels else torch.zeros((0,), dtype=torch.long)
                updated_targets[i]['area'] = torch.cat(new_area, dim=0) if new_area else torch.zeros((0,), dtype=torch.float32)
                updated_targets[i]['mixup'] = torch.cat(new_mix, dim=0) if new_mix else torch.zeros((0,), dtype=torch.float32)

            targets = updated_targets


            if self.data_vis:
                self._save_mixup_visualization(images_ir, images_rgb, updated_targets)

        return images_ir, images_rgb, targets


    def _save_mixup_visualization(self, images_ir, images_rgb, targets):
        """同时保存 IR 和 RGB 的混合结果"""
        for i in range(len(targets)):

            ir_img = (images_ir[i] * 255).byte().permute(1,2,0).numpy()
            Image.fromarray(ir_img).save(f"{self.vis_save}/ir_{i}_mix.jpg")


            rgb_img = (images_rgb[i] * 255).byte().permute(1,2,0).numpy()
            Image.fromarray(rgb_img).save(f"{self.vis_save}/rgb_{i}_mix.jpg")


    def __call__(self, items):

        images_ir = torch.cat([x[0][None] for x in items], dim=0)
        images_rgb = torch.cat([x[1][None] for x in items], dim=0)
        targets = [x[2] for x in items]


        images_ir, images_rgb, targets = self.apply_mixup(images_ir, images_rgb, targets)


        if self.scales is not None and self.epoch < self.stop_epoch:
            sz = random.choice(self.scales)
            images_ir = F.interpolate(images_ir, size=sz)
            images_rgb = F.interpolate(images_rgb, size=sz)

            if 'masks' in targets[0]:

                for tg in targets:
                    tg['masks'] = F.interpolate(tg['masks'], size=sz, mode='nearest')

        return images_ir, images_rgb, targets


def visualize_images(images_ir, images_rgb, targets, save_path=None):
        """可视化IR和RGB图像及其目标"""
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))


        for i in range(min(4, images_ir.shape[0])):

            ir_img = images_ir[i][0].cpu().numpy()
            ir_img = (ir_img - ir_img.min()) / (ir_img.max() - ir_img.min())


            rgb_img = tensor_to_image(images_rgb[i])


            axes[0, i].imshow(ir_img, cmap='jet')
            axes[0, i].set_title(f'IR {images_ir.shape[-2:]}')
            axes[0, i].axis('off')


            axes[1, i].imshow(rgb_img)
            axes[1, i].set_title(f'RGB {images_rgb.shape[-2:]}')
            axes[1, i].axis('off')

        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        else:
            plt.show()
        plt.close()

def tensor_to_image(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        """将归一化的张量转换为可显示的图像"""
        tensor = tensor.clone().cpu().detach()


        if mean and std:
            for t, m, s in zip(tensor, mean, std):
                t.mul_(s).add_(m)


        image = tensor.permute(1, 2, 0).numpy()

        image = np.clip(image, 0, 1)
        return image
