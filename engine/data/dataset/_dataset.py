# Modified for the DEIM-RGBT release; see docs/CHANGES.md.
"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import torch
import torch.utils.data as data


class DetDataset(data.Dataset):
    def __getitem__(self, index):

        img_ir, img_rgb, target = self.load_item(index)
        if self.transforms is not None:

            img_ir, img_rgb, target, _ = self.transforms(img_ir, img_rgb, target, self)
        return img_ir, img_rgb, target

    def load_item(self, index):
        raise NotImplementedError("需返回 (IR_img, RGB_img, target)")

    def set_epoch(self, epoch) -> None:
        self._epoch = epoch

    @property
    def epoch(self):
        return self._epoch if hasattr(self, '_epoch') else -1
