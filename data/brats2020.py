#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@File  : brats2020.py
@Author: CWD
@Date  : 2026/3/8
@Desc  : 
"""

from monai.transforms import MapTransform, Compose, EnsureChannelFirstd, \
    RandCropByPosNegLabeld, RandFlipd, RandRotate90d, RandScaleIntensityd, RandShiftIntensityd, EnsureTyped, \
    ResizeWithPadOrCropd
from data.utils import Blosc2Reader4nnUNetv2Preprocessing, WriteFilenameOrObj
import numpy as np
import torch


class ConvertToBraTSRegionsd(MapTransform):
    """
    输入数据:
        0: Background
        1: Edema (原 BraTS label 2)
        2: NCR/NET (原 BraTS label 1)
        3: Enhancing (原 BraTS label 4)

    输出通道:
        Channel 0 (Whole Tumor, WT): 包含所有肿瘤区域 (1 + 2 + 3)
        Channel 1 (Tumor Core, TC):  包含坏死和增强区域 (2 + 3)
        Channel 2 (Enhancing, ET):   仅包含增强区域 (3)
    """

    def __init__(self, keys, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            lbl = d[key]

            if lbl.shape[0] == 1:
                if isinstance(lbl, torch.Tensor):
                    lbl = lbl.squeeze(0)
                else:
                    lbl = lbl.squeeze(0)

            wt = (lbl == 1) | (lbl == 2) | (lbl == 3)
            tc = (lbl == 2) | (lbl == 3)
            et = (lbl == 3)

            if isinstance(lbl, torch.Tensor):
                d[key] = torch.stack([wt, tc, et], dim=0).float()
            else:
                d[key] = np.stack([wt, tc, et], axis=0).astype(np.float32)

        return d


def get_train_transform(roi):
    return Compose([
        Blosc2Reader4nnUNetv2Preprocessing(keys=['image', 'label'], label_key='label'),
        EnsureChannelFirstd(keys=["image", "label"], channel_dim=0),
        ConvertToBraTSRegionsd(keys=["label"]),
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=roi,
            pos=1, neg=1, num_samples=1,
            allow_smaller=True
        ),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
        RandScaleIntensityd(
            keys=["image"],
            factors=0.25,
            prob=0.15
        ),
        RandShiftIntensityd(
            keys=["image"],
            offsets=0.10,
            prob=0.15
        ),
        ResizeWithPadOrCropd(
            keys=['image', 'label'],
            spatial_size=roi,
            mode='constant'
        ),
        EnsureTyped(keys=["image", "label"], track_meta=False),
    ])


def get_val_transform():
    return Compose([
        Blosc2Reader4nnUNetv2Preprocessing(keys=['image', 'label'], label_key='label', save_filename_or_obj=True),
        EnsureChannelFirstd(keys=["image", "label"], channel_dim=0),
        ConvertToBraTSRegionsd(keys=["label"]),
        EnsureTyped(keys=["image", "label"], track_meta=True),
        WriteFilenameOrObj(keys=["image", "label"])
    ])


def save_img(output_tensor):
    if output_tensor.ndim == 4:
        wt = output_tensor[0]
        tc = output_tensor[1]
        et = output_tensor[2]
    elif output_tensor.ndim == 5:
        wt = output_tensor[:, 0]
        tc = output_tensor[:, 1]
        et = output_tensor[:, 2]
    else:
        raise ValueError("Unsupported shape")
    reconstructed_label = torch.zeros_like(wt)
    reconstructed_label[wt == 1] = 1
    reconstructed_label[tc == 1] = 2
    reconstructed_label[et == 1] = 3

    return reconstructed_label