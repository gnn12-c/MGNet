#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@File  : callbacks.py
@Author: CWD
@Date  : 2026/3/27
@Desc  : 
"""

import logging
import random
import shutil
import numpy as np
import torch
from pathlib import Path
from typing import Optional

import lightning.pytorch as pl
from lightning.pytorch.callbacks.callback import Callback

log = logging.getLogger(__name__)


class AESnapshotCallback(Callback):
    def __init__(
            self,
            monitor: str = "val_mean_dice",
            mode: str = "max",
            save_dir: str = "./ae_dataset",
            keep_prob: float = 0.3,
    ):
        super().__init__()
        self.monitor = monitor
        self.mode = mode
        self.save_dir = Path(save_dir)
        self.keep_prob = keep_prob

        self.mode_dict = {"min": torch.lt, "max": torch.gt}
        self.monitor_op = self.mode_dict[self.mode]

        torch_inf = torch.tensor(torch.inf)
        self.best_score = torch_inf if self.monitor_op == torch.lt else -torch_inf

        self.temp_dir = self.save_dir / "temp_snapshots"

    def setup(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", stage: str) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def on_validation_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        for f in self.temp_dir.glob("*.npy"):
            f.unlink()

    def on_validation_batch_end(
            self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", outputs, batch, batch_idx, dataloader_idx=0
    ) -> None:
        if not hasattr(pl_module, '_ae_prob_map'):
            return

        probs = pl_module._ae_prob_map.detach().cpu().numpy().astype(np.float16)

        batch_size = probs.shape[0]
        for i in range(batch_size):
            if random.random() > self.keep_prob:
                continue

            try:
                file_name = batch["image_meta_dict"]["filename_or_obj"][i]
                base_name = Path(file_name).stem.split('.')[0]
            except (KeyError, TypeError):
                base_name = f"epoch_{trainer.current_epoch}_b{batch_idx}_s{i}"

            file_path = self.temp_dir / f"{base_name}.npy"
            np.save(file_path, probs[i])

        del pl_module._ae_prob_map

    def on_validation_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        logs = trainer.callback_metrics
        current_score = logs.get(self.monitor)

        if current_score is None:
            return

        if self.monitor_op(current_score, self.best_score.to(current_score.device)):
            self.best_score = current_score

            target_dir = self.save_dir / f"epoch_{trainer.current_epoch}"
            target_dir.mkdir(parents=True, exist_ok=True)

            saved_count = 0
            for f in self.temp_dir.glob("*.npy"):
                f.rename(target_dir / f.name)
                saved_count += 1

            log.info(f"✨ 指标提升，已固化 {saved_count} 个预测结果至 {target_dir}")
        else:
            for f in self.temp_dir.glob("*.npy"):
                f.unlink()