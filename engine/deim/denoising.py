# Modified for the DEIM-RGBT release; see docs/CHANGES.md.
"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
Modifications Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import torch
import torch.nn as nn

from .utils import inverse_sigmoid
from .box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh


def get_contrastive_denoising_training_group(
    targets,
    num_classes,
    num_queries,
    class_embed,
    num_denoising=100,
    label_noise_ratio=0.5,
    base_box_noise_scale=1.0,
    ir_noise_scale=1.0,
    rgb_noise_scale=1.0,
    fusion_module = None,
):
    """
    Pair-level 模态感知 CND（兼容 RT-DETR / DN-DETR 元信息）。
    - 每个 targets[i] 对应一对 (IR_i, RGB_i)，共享同一组 GT。
    - 加噪在pair的GT上进行，但对IR与RGB分别应用不同强度。
    - Assumption: downstream 融合/encoder 会把特征组织为 [IRs..., RGBs...]，
      因此我们生成的 per-image 去噪 queries 顺序与之对应。
    Returns:
      input_query_logits_pair, input_query_bbox_unact_pair, attn_mask, dn_meta_pair
    """

    if num_denoising <= 0:
        return None, None, None, None

    device = targets[0]['labels'].device
    num_pairs = len(targets)
    bs_pairs = num_pairs
    bs_images = num_pairs * 2


    num_gts = [len(t['labels']) for t in targets]
    max_gt_num = max(num_gts)
    if max_gt_num == 0:
        return None, None, None, None


    input_query_class_pair = torch.full([bs_pairs, max_gt_num], num_classes, dtype=torch.int32, device=device)
    input_query_bbox_pair = torch.zeros([bs_pairs, max_gt_num, 4], device=device)
    pad_gt_mask_pair = torch.zeros([bs_pairs, max_gt_num], dtype=torch.bool, device=device)

    for i in range(bs_pairs):
        n = num_gts[i]
        if n > 0:
            input_query_class_pair[i, :n] = targets[i]['labels']
            input_query_bbox_pair[i, :n] = targets[i]['boxes']
            pad_gt_mask_pair[i, :n] = 1


    num_group = max(1, num_denoising // max_gt_num)

    input_query_class_pair = input_query_class_pair.tile([1, 2 * num_group])
    input_query_bbox_pair = input_query_bbox_pair.tile([1, 2 * num_group, 1])
    pad_gt_mask_pair = pad_gt_mask_pair.tile([1, 2 * num_group])


    input_query_class_images = torch.cat([input_query_class_pair, input_query_class_pair], dim=0)
    input_query_bbox_images = torch.cat([input_query_bbox_pair, input_query_bbox_pair], dim=0)
    pad_gt_mask_images = torch.cat([pad_gt_mask_pair, pad_gt_mask_pair], dim=0)


    negative_gt_mask = torch.zeros([bs_images, max_gt_num * 2, 1], device=device)
    negative_gt_mask[:, max_gt_num:] = 1
    negative_gt_mask = negative_gt_mask.tile([1, num_group, 1])

    positive_gt_mask = (1 - negative_gt_mask).squeeze(-1) * pad_gt_mask_images

    dn_positive_idx_flat = torch.nonzero(positive_gt_mask)[:, 1]

    splits = []
    for n in num_gts:
        splits.append(n * num_group)

    splits_images = splits + splits

    dn_positive_idx = list(torch.split(dn_positive_idx_flat, splits_images))


    num_denoising_actual = int(max_gt_num * 2 * num_group)

    num_denoising = num_denoising_actual


    if label_noise_ratio > 0:
        mask = torch.rand_like(input_query_class_images, dtype=torch.float, device=device) < (label_noise_ratio * 0.5)
        new_label = torch.randint_like(input_query_class_images, 0, num_classes, dtype=input_query_class_images.dtype)
        input_query_class_images = torch.where(mask & pad_gt_mask_images, new_label, input_query_class_images)


    known_bbox = box_cxcywh_to_xyxy(input_query_bbox_images)

    wh = input_query_bbox_images[..., 2:] * 0.5
    diff = wh.repeat(1, 1, 2) * base_box_noise_scale

    rand_sign = torch.randint_like(input_query_bbox_images, 0, 2, device=device) * 2.0 - 1.0
    rand_part = torch.rand_like(input_query_bbox_images, device=device)
    rand_part = (rand_part + 1.0) * negative_gt_mask + rand_part * (1 - negative_gt_mask)


    modality_flags = torch.cat([
        torch.zeros(bs_pairs, device=device, dtype=torch.float32),
        torch.ones(bs_pairs, device=device, dtype=torch.float32)
    ], dim=0).view(bs_images, 1, 1)


    per_image_scale = modality_flags * rgb_noise_scale + (1.0 - modality_flags) * ir_noise_scale

    per_image_scale4 = per_image_scale.expand(-1, input_query_bbox_images.size(1), 4)


    known_bbox = known_bbox + rand_sign * rand_part * diff * per_image_scale4
    known_bbox = torch.clamp(known_bbox, 0.0, 1.0)
    input_query_bbox_images = box_xyxy_to_cxcywh(known_bbox)
    input_query_bbox_images[input_query_bbox_images < 0] *= -1
    input_query_bbox_unact = inverse_sigmoid(input_query_bbox_images)


    try:
        input_query_logits = class_embed(input_query_class_images)
    except Exception:
        weight = getattr(class_embed, 'weight', None)
        if weight is not None:
            input_query_logits = weight[input_query_class_images.long()]
        else:

            D = 256
            input_query_logits = torch.zeros(input_query_class_images.shape[0],
                                             input_query_class_images.shape[1], D, device=device)


    tgt_size = num_denoising + num_queries
    attn_mask = torch.full([tgt_size, tgt_size], False, dtype=torch.bool, device=device)

    attn_mask[num_denoising:, :num_denoising] = True


    for i in range(num_group):
        start = max_gt_num * 2 * i
        end = max_gt_num * 2 * (i + 1)
        if i == 0:
            attn_mask[start:end, end:num_denoising] = True
        elif i == num_group - 1:
            attn_mask[start:end, :start] = True
        else:
            attn_mask[start:end, end:num_denoising] = True
            attn_mask[start:end, :start] = True


    P = bs_pairs
    assert input_query_bbox_unact.size(0) == 2 * P, "expect 2*P images in input_query_bbox_unact"


    ir_bbox_unact = input_query_bbox_unact[:P]
    rgb_bbox_unact = input_query_bbox_unact[P:2*P]
    input_query_bbox_unact_pair, _ = fusion_module(ir_bbox_unact, rgb_bbox_unact)


    ir_logits = input_query_logits[:P]
    rgb_logits = input_query_logits[P:2*P]
    input_query_logits_pair, _ = fusion_module(ir_logits, rgb_logits)


    dn_positive_idx_pair = []
    for i in range(P):
        ir_idx = dn_positive_idx[i]
        rgb_idx = dn_positive_idx[i + P]

        if ir_idx.numel() == 0 and rgb_idx.numel() == 0:
            dn_positive_idx_pair.append(ir_idx)
        elif ir_idx.numel() == 0:
            dn_positive_idx_pair.append(torch.unique(rgb_idx))
        elif rgb_idx.numel() == 0:
            dn_positive_idx_pair.append(torch.unique(ir_idx))
        else:
            merged = torch.unique(torch.cat([ir_idx, rgb_idx], dim=0))
            dn_positive_idx_pair.append(merged)


    dn_meta_pair = {
        "dn_positive_idx": dn_positive_idx_pair,
        "dn_num_group": num_group,
        "dn_num_split": [num_denoising, num_queries],

        "per_pair_scale": (ir_noise_scale + rgb_noise_scale) * 0.5,
        "per_pair_modality_flags": None,
    }


    return input_query_logits_pair, input_query_bbox_unact_pair, attn_mask, dn_meta_pair
