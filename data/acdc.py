#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@File  : acdc.py
@Author: CWD
@Date  : 2026/4/10
@Desc  : 
"""
from monai.transforms import Compose, EnsureChannelFirstd, \
    RandCropByPosNegLabeld, RandFlipd, RandRotate90d, RandScaleIntensityd, RandShiftIntensityd, EnsureTyped, \
    ResizeWithPadOrCropd
from data.utils import Blosc2Reader4nnUNetv2Preprocessing, WriteFilenameOrObj


def get_train_transform(roi):
    return Compose([
        Blosc2Reader4nnUNetv2Preprocessing(keys=['image', 'label'], label_key='label'),
        EnsureChannelFirstd(keys=["image", "label"], channel_dim=0),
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
        EnsureTyped(keys=["image", "label"], track_meta=True),
        WriteFilenameOrObj(keys=["image", "label"])
    ])

