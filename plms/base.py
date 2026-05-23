import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as pl
from monai.inferers import SlidingWindowInferer
from monai.losses import DiceLoss, DiceCELoss
from .optimizers import (
    build_adamw,
    build_warmup_cosine_scheduler,
    build_warmup_hold_cosine_scheduler, build_warmup_poly_with_min_lr_scheduler,
)

class SegmentationPLMBase(pl.LightningModule):
    def __init__(self, optim, val_roi, sw_batch_size, model):
        super().__init__()
        self.max_epochs = optim["max_epochs"]
        warmup_epochs = optim.get("warmup_epochs", None)
        hold_epochs = optim.get("hold_epochs", None)
        self.warmup_epochs = warmup_epochs if warmup_epochs is not None else 0
        self.hold_epochs = hold_epochs if hold_epochs is not None else 0
        self.lr = optim["lr"]
        self.weight_decay = optim["weight_decay"]
        # self.val_roi = val_roi
        # self.sw_batch_size = sw_batch_size
        self.model = model

        self.sw_inferer = SlidingWindowInferer(
            roi_size=val_roi,
            sw_batch_size=sw_batch_size,
            overlap=0.5,
            mode="gaussian",
        )

    def configure_optimizers(self):
        optimizer = build_adamw(self.model, self.lr, self.weight_decay)
        if self.max_epochs is None:
            return optimizer
        if self.max_epochs <= (self.warmup_epochs + self.hold_epochs):
            raise ValueError('max_epochs <= (warmup_epochs + hold_epochs)')

        if self.hold_epochs > 0:
            return build_warmup_hold_cosine_scheduler(
                optimizer=optimizer,
                max_epochs=self.max_epochs,
                warmup_epochs=self.warmup_epochs,
                hold_epochs=self.hold_epochs,
                lr=self.lr,
            )

        return build_warmup_cosine_scheduler(
            optimizer=optimizer,
            max_epochs=self.max_epochs,
            warmup_epochs=self.warmup_epochs,
            lr=self.lr,
        )


class BinarySegmentationPLM(SegmentationPLMBase):
    def __init__(self, optim, val_roi, sw_batch_size, model, w_ce_dice=None, ds_weights=None, loss_fn=None):
        super().__init__(optim, val_roi, sw_batch_size, model)

        self.ce_loss = loss_fn if loss_fn is not None else nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss(
            to_onehot_y=False,
            sigmoid=True,
            softmax=False,
            include_background=True,
            batch=True,
        )
        self.w_ce_dice = w_ce_dice if w_ce_dice else (1, 1)
        self.ds_weights = ds_weights if ds_weights is not None else [0.5, 0.25, 0.125, 0.0625]

    def training_step(self, batch, batch_idx):
        image = batch['image']
        label = batch['label']
        outputs = self.model(image)

        if isinstance(outputs, torch.Tensor) and outputs.ndim == 6:
            final_logits = outputs[:, 0, ...]
            ds_logits_list = [outputs[:, i, ...] for i in range(1, outputs.shape[1])]
        elif isinstance(outputs, (list, tuple)):
            final_logits = outputs[0]
            ds_logits_list = outputs[1:]
        else:
            final_logits = outputs
            ds_logits_list = []

        loss_ce_main = self.ce_loss(final_logits, label)
        loss_dice_main = self.dice_loss(final_logits, label)
        loss_main = self.w_ce_dice[0] * loss_ce_main + self.w_ce_dice[1] * loss_dice_main
        loss_ds = 0.0
        if ds_logits_list:
            num_ds_outputs = len(ds_logits_list)
            weights = self.ds_weights[:num_ds_outputs]
            target_size = label.shape[2:]
            for i, logits in enumerate(ds_logits_list):
                logits_upsampled = F.interpolate(
                    logits,
                    size=target_size,
                    mode='trilinear',
                    align_corners=False
                )
                loss_ce_ds = self.ce_loss(logits_upsampled, label)
                loss_dice_ds = self.dice_loss(logits_upsampled, label)
                step_loss = self.w_ce_dice[0] * loss_ce_ds + self.w_ce_dice[1] * loss_dice_ds
                loss_ds += weights[i] * step_loss
        total_loss = loss_main + loss_ds
        self.log('train_loss_main', loss_main, on_step=True, on_epoch=True, logger=True, sync_dist=True, prog_bar=True)
        self.log('train_loss_ds', loss_ds, on_step=True, on_epoch=True, logger=True, sync_dist=True, prog_bar=False)
        self.log('train_loss_total', total_loss, on_step=True, on_epoch=True, logger=True, sync_dist=True,
                 prog_bar=False)
        return total_loss


class MultiClassSegmentationPLM(SegmentationPLMBase):
    def __init__(self, optim, val_roi, sw_batch_size, model, ds_weights=None, loss_fn=None):
        super().__init__(optim, val_roi, sw_batch_size, model)
        self.loss_fn = loss_fn if loss_fn is not None else DiceCELoss(to_onehot_y=True, softmax=True)
        self.ds_weights = ds_weights if ds_weights is not None else [0.5, 0.25, 0.125, 0.0625]

    def training_step(self, batch, batch_idx):
        image = batch['image']
        label = batch['label']
        outputs = self.model(image)

        if isinstance(outputs, torch.Tensor) and outputs.ndim == 6:
            final_logits = outputs[:, 0, ...]
            ds_logits_list = [outputs[:, i, ...] for i in range(1, outputs.shape[1])]
        elif isinstance(outputs, (list, tuple)):
            final_logits = outputs[0]
            ds_logits_list = outputs[1:]
        else:
            final_logits = outputs
            ds_logits_list = []

        loss_main = self.loss_fn(final_logits, label)
        loss_ds = 0.0
        if ds_logits_list:
            num_ds_outputs = len(ds_logits_list)
            weights = self.ds_weights[:num_ds_outputs]
            target_size = label.shape[2:]
            for i, logits in enumerate(ds_logits_list):
                logits_upsampled = F.interpolate(
                    logits,
                    size=target_size,
                    mode='trilinear',
                    align_corners=False
                )
                step_loss = self.loss_fn(logits_upsampled, label)
                loss_ds += weights[i] * step_loss
        total_loss = loss_main + loss_ds
        self.log('train_loss_main', loss_main, on_step=True, on_epoch=True, logger=True, sync_dist=True, prog_bar=True)
        self.log('train_loss_ds', loss_ds, on_step=True, on_epoch=True, logger=True, sync_dist=True, prog_bar=False)
        self.log('train_loss_total', total_loss, on_step=True, on_epoch=True, logger=True, sync_dist=True,
                 prog_bar=False)
        return total_loss