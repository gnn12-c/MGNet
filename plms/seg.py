#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@File  : seg.py
@Author: CWD
@Date  : 2026/3/9
@Desc  : 
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.metrics import compute_dice
from monai.networks.utils import one_hot
from plms.base import BinarySegmentationPLM, MultiClassSegmentationPLM


class AMOSPLM(MultiClassSegmentationPLM):
    def __init__(self, *args, **keyword):
        super().__init__(*args, **keyword)
        self.num_classes = 16

    def validation_step(self, batch, batch_idx):
        image = batch['image']
        label = batch['label']

        def _forward_fn(x):
            outputs = self.model(x)
            if isinstance(outputs, torch.Tensor) and outputs.ndim == 6:
                return outputs[:, 0, ...]
            elif isinstance(outputs, (list, tuple)):
                return outputs[0]
            return outputs

        val_outputs = self.sw_inferer(image, _forward_fn)
        val_pred_class = torch.argmax(val_outputs, dim=1, keepdim=True)
        val_pred_onehot = one_hot(val_pred_class, num_classes=self.num_classes, dim=1)
        val_label_onehot = one_hot(label, num_classes=self.num_classes, dim=1)

        val_dice_scores = compute_dice(
            y_pred=val_pred_onehot,
            y=val_label_onehot,
            include_background=False
        )

        if torch.isnan(val_dice_scores).any():
            val_dice_scores = torch.nan_to_num(val_dice_scores, nan=1.0)


        self.log('val_mean_dice', val_dice_scores.mean(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_dice_Spleen', val_dice_scores[:, 0].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_Right_Kidney', val_dice_scores[:, 1].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_Left_Kidney', val_dice_scores[:, 2].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_Gallbladder', val_dice_scores[:, 3].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_Esophagus', val_dice_scores[:, 4].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_Liver', val_dice_scores[:, 5].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_Stomach', val_dice_scores[:, 6].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_Aorta', val_dice_scores[:, 7].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_Inferior_Vena_Cava', val_dice_scores[:, 8].mean(), on_step=False, on_epoch=True,
                 prog_bar=True, sync_dist=True)
        self.log('val_dice_Pancreas', val_dice_scores[:, 9].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_Right_Adrenal_Gland', val_dice_scores[:, 10].mean(), on_step=False, on_epoch=True,
                 prog_bar=True, sync_dist=True)
        self.log('val_dice_Left_Adrenal_Gland', val_dice_scores[:, 11].mean(), on_step=False, on_epoch=True,
                 prog_bar=True, sync_dist=True)
        self.log('val_dice_Duodenum', val_dice_scores[:, 12].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_Bladder', val_dice_scores[:, 13].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_Prostate_Uterus', val_dice_scores[:, 14].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)


class BraTS2020PLM(BinarySegmentationPLM):
    def validation_step(self, batch, batch_idx):
        image = batch['image']
        label = batch['label']

        def _forward_fn(x):
            outputs = self.model(x)
            if isinstance(outputs, torch.Tensor) and outputs.ndim == 6:
                return outputs[:, 0, ...]
            elif isinstance(outputs, (list, tuple)):
                return outputs[0]
            return outputs

        val_outputs = self.sw_inferer(image, _forward_fn)
        val_outputs = torch.sigmoid(val_outputs)
        val_pred_binary = (val_outputs > 0.5).float()
        val_dice_scores = compute_dice(
            y_pred=val_pred_binary,
            y=label,
            include_background=True
        )
        val_dice_scores = torch.nan_to_num(val_dice_scores, nan=1.0)
        self.log('val_mean_dice', val_dice_scores.mean(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_dice_WT', val_dice_scores[:, 0].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_TC', val_dice_scores[:, 1].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)
        self.log('val_dice_ET', val_dice_scores[:, 2].mean(), on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True)


class ACDCPLM(MultiClassSegmentationPLM):
    def __init__(self, *args, **keyword):
        super().__init__(*args, **keyword)
        self.num_classes = 4

    def validation_step(self, batch, batch_idx):
        image = batch['image']
        label = batch['label']

        def _forward_fn(x):
            outputs = self.model(x)
            if isinstance(outputs, torch.Tensor) and outputs.ndim == 6:
                return outputs[:, 0, ...]
            elif isinstance(outputs, (list, tuple)):
                return outputs[0]
            return outputs

        val_outputs = self.sw_inferer(image, _forward_fn)

        val_pred_class = torch.argmax(val_outputs, dim=1, keepdim=True)  # [B, 1, H, W, D]
        val_pred_onehot = one_hot(val_pred_class, num_classes=self.num_classes, dim=1)
        val_label_onehot = one_hot(label, num_classes=self.num_classes, dim=1)

        val_dice_scores = compute_dice(
            y_pred=val_pred_onehot,
            y=val_label_onehot,
            include_background=False
        )

        if torch.isnan(val_dice_scores).any():
            val_dice_scores = torch.nan_to_num(val_dice_scores, nan=1.0)

        self.log('val_mean_dice', val_dice_scores.mean(), on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_dice_RV', val_dice_scores[:, 0].mean(), on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_dice_MLV', val_dice_scores[:, 1].mean(), on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_dice_LVC', val_dice_scores[:, 2].mean(), on_step=False, on_epoch=True, prog_bar=True)



class FeTAPLM(MultiClassSegmentationPLM):
    def __init__(self, *args, **keyword):
        super().__init__(*args, **keyword)
        self.num_classes = 8

    def validation_step(self, batch, batch_idx):
        image = batch['image']
        label = batch['label']

        def _forward_fn(x):
            outputs = self.model(x)
            if isinstance(outputs, torch.Tensor) and outputs.ndim == 6:
                return outputs[:, 0, ...]
            elif isinstance(outputs, (list, tuple)):
                return outputs[0]
            return outputs

        val_outputs = self.sw_inferer(image, _forward_fn)
        val_pred_class = torch.argmax(val_outputs, dim=1, keepdim=True)
        val_pred_onehot = one_hot(val_pred_class, num_classes=self.num_classes, dim=1)
        val_label_onehot = one_hot(label, num_classes=self.num_classes, dim=1)

        val_dice_scores = compute_dice(
            y_pred=val_pred_onehot,
            y=val_label_onehot,
            include_background=False
        )

        if torch.isnan(val_dice_scores).any():
            val_dice_scores = torch.nan_to_num(val_dice_scores, nan=1.0)

        self.log('val_mean_dice', val_dice_scores.mean(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_dice_External_CSF', val_dice_scores[:, 0].mean(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_dice_Grey_Matter', val_dice_scores[:, 1].mean(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_dice_White_Matter', val_dice_scores[:, 2].mean(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_dice_Ventricles', val_dice_scores[:, 3].mean(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_dice_Cerebellum', val_dice_scores[:, 4].mean(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_dice_Deep_Grey_Matter', val_dice_scores[:, 5].mean(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_dice_Brainstem', val_dice_scores[:, 6].mean(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)






# from losses.bscnp import BoundaryMaxSup_SCNPLoss3D, SCNP_BCELoss3D
# from losses.maxsup import MaxSupBCELoss
# class DecoupledDeepSupervisionPLM(SegmentationPLMBase):
#     def __init__(
#             self,
#             optim,
#             val_roi,
#             sw_batch_size,
#             model,
#             w_ce_dice=None,
#             ds_weights=None,
#             wt_channel_idx=0  # 默认 WT 在 label 的第 0 个通道
#     ):
#         super().__init__(optim, val_roi, sw_batch_size, model)
#
#         # 损失函数 (因为是 Multi-label 设定，BCEWithLogits + Sigmoid Dice 是最标准的)
#         self.ce_loss = nn.BCEWithLogitsLoss()
#         self.dice_loss = DiceLoss(
#             to_onehot_y=False,
#             sigmoid=True,  # 关键：多分类和二分类都在通道独立计算
#             softmax=False,
#             include_background=True,
#             batch=True,
#         )
#         self.maxup_loss = SCNP_BCELoss3D()
#
#         self.w_ce_dice = w_ce_dice if w_ce_dice else (1.0, 1.0, 1.0)
#         # 深监督权重 (注意：顺序通常是从深层(低分辨率)到浅层(高分辨率))
#         self.ds_weights = ds_weights if ds_weights is not None else [0.25, 0.5, 0.75]
#         self.wt_channel_idx = wt_channel_idx
#
#     def compute_loss(self, logits, target):
#         """辅助函数：计算单个尺度的 CE + Dice 联合损失"""
#         loss_ce = self.ce_loss(logits, target)
#         loss_dice = self.dice_loss(logits, target)
#         return self.w_ce_dice[0] * loss_ce + self.w_ce_dice[1] * loss_dice
#
#     def compute_bin_mask_loss(self, logits, target):
#         loss_maxup = self.maxup_loss(logits, target)
#         loss_dice = self.dice_loss(logits, target)
#         return loss_maxup + loss_dice
#
#     def training_step(self, batch, batch_idx):
#         image = batch['image']
#         label = batch['label']  # 形状: [B, 3, H, W, D]
#
#         # 提取二分类专用的 WT 标签 (保持维度为 [B, 1, H, W, D])
#         label_wt = label[:, self.wt_channel_idx:self.wt_channel_idx + 1, ...]
#
#         # 前向传播：获取多分类和二分类的 logits 列表
#         # 假设你的 UNet 训练时返回: (all_multi_logits, all_bin_logits)
#         # 其中 all_multi_logits 的最后一个元素是最高分辨率的最终预测
#         multi_logits_list, bin_logits_list = self.model(image)
#
#         # self.maxup_loss.set_epoch(self.current_epoch)
#         # 1. 计算主损失 (最高分辨率的多分类输出)
#         final_multi_logits = multi_logits_list[-1]
#         loss_main = self.compute_loss(final_multi_logits, label.float())
#
#         # 2. 计算外层 U-Net 的多分类深监督损失 (遍历除了最后一个之外的输出)
#         loss_ds_multi = 0.0
#         ds_multi_outputs = multi_logits_list[:-1]
#         for i, logits in enumerate(ds_multi_outputs):
#             label_downsampled = F.interpolate(
#                 label.float(), size=logits.shape[2:], mode='nearest'
#             )
#             step_loss = self.compute_loss(logits, label_downsampled)
#             # 动态匹配权重，防止列表长度不一致报错
#             weight = self.ds_weights[i] if i < len(self.ds_weights) else 0.1
#             loss_ds_multi += weight * step_loss
#
#         # 3. 计算内层 MiniUnet 的二分类深监督损失 (只针对 WT)
#         loss_ds_bin = 0.0
#         for i, logits in enumerate(bin_logits_list):
#             label_wt_downsampled = F.interpolate(
#                 label_wt.float(), size=logits.shape[2:], mode='nearest'
#             )
#             step_loss = self.compute_bin_mask_loss(logits, label_wt_downsampled)
#             weight = self.ds_weights[i] if i < len(self.ds_weights) else 0.1
#             loss_ds_bin += weight * step_loss
#
#         # 汇总总损失
#         total_loss = loss_main + loss_ds_multi + loss_ds_bin
#
#         # 记录日志
#         self.log('train_loss_main', loss_main, on_step=True, on_epoch=True, logger=True, sync_dist=True, prog_bar=True)
#         self.log('train_loss_ds_multi', loss_ds_multi, on_step=True, on_epoch=True, logger=True, sync_dist=True, prog_bar=True)
#         self.log('train_loss_ds_bin', loss_ds_bin, on_step=True, on_epoch=True, logger=True, sync_dist=True, prog_bar=True)
#         self.log('train_loss_total', total_loss, on_step=True, on_epoch=True, logger=True, sync_dist=True,
#                  prog_bar=False)
#
#         return total_loss
#
#     def validation_step(self, batch, batch_idx):
#         image = batch['image']
#         label = batch['label']
#
#         # 在验证推理时，我们只需要最终的、最高分辨率的多分类预测
#         def _forward_fn(x):
#             outputs = self.model(x)
#             if isinstance(outputs, tuple) or isinstance(outputs, list):
#                 # 假设模型在 eval 模式下依然返回元组 (multi_list, bin_list)
#                 # 我们提取 multi_list 的最后一个元素
#                 return outputs[0][-1]
#                 # 如果你在模型里写了 if not self.training: return final_logits，则直接返回
#             return outputs
#
#         # 滑动窗口推理
#         val_outputs = self.sw_inferer(image, _forward_fn)
#
#         # 激活并二值化预测结果 (BraTS 多标签设定)
#         val_outputs = torch.sigmoid(val_outputs)
#         val_pred_binary = (val_outputs > 0.5).float()
#
#         # 计算各通道的 Dice 分数
#         val_dice_scores = compute_dice(
#             y_pred=val_pred_binary,
#             y=label,
#             include_background=True  # 因为我们在算 loss 时用了 sigmoid，这里独立计算每个通道
#         )
#
#         val_dice_scores = torch.nan_to_num(val_dice_scores, nan=1.0)
#
#         # 记录指标 (假设通道顺序：0=WT, 1=TC, 2=ET)
#         self.log('val_mean_dice', val_dice_scores.mean(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
#         self.log('val_dice_WT', val_dice_scores[:, 0].mean(), on_step=False, on_epoch=True, prog_bar=True,
#                  sync_dist=True)
#         self.log('val_dice_TC', val_dice_scores[:, 1].mean(), on_step=False, on_epoch=True, prog_bar=True,
#                  sync_dist=True)
#         self.log('val_dice_ET', val_dice_scores[:, 2].mean(), on_step=False, on_epoch=True, prog_bar=True,
#                  sync_dist=True)