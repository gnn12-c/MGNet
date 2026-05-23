#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@File  : kf_train.py
@Author: CWD
@Date  : 2026/4/25
@Desc  : 
"""
import datetime
import glob
import json
from pathlib import Path

import hydra
import lightning as pl
import torch
import wandb
from data.utils import get_data_path_dicts
from hydra.utils import instantiate
from lightning import seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from monai.data import CacheDataset, DataLoader
from sklearn.model_selection import KFold


from monai.utils.enums import TraceKeys
torch.serialization.add_safe_globals([TraceKeys])


@hydra.main(config_path="configs", config_name="train", version_base="1.3.2")
def main(cfg):
    seed_everything(cfg.seed, True)
    torch.set_float32_matmul_precision("medium")

    has_val_folder = cfg.data.get("val_image_path") is not None and cfg.data.get("val_label_path") is not None

    is_pre_split = False

    if has_val_folder:
        print("Detected separate train and val folders. Using folder-based split.")
        is_pre_split = True
        train_data = get_data_path_dicts([
            {"key": cfg.data.image_key, "path": cfg.data.train_image_path, "format": cfg.data.format},
            {"key": cfg.data.label_key, "path": cfg.data.train_label_path, "format": cfg.data.format},
        ])
        val_data = get_data_path_dicts([
            {"key": cfg.data.image_key, "path": cfg.data.val_image_path, "format": cfg.data.format},
            {"key": cfg.data.label_key, "path": cfg.data.val_label_path, "format": cfg.data.format},
        ])
        fold_iterator = iter_folder_split(train_data, val_data)

    else:
        all_data = get_data_path_dicts([
            {
                "key": cfg.data.image_key,
                "path": cfg.data.train_image_path,
                "format": cfg.data.format,
            },
            {
                "key": cfg.data.label_key,
                "path": cfg.data.train_label_path,
                "format": cfg.data.format,
            },
        ])

        split_json_path = resolve_split_json_path(cfg)
        if split_json_path is not None and split_json_path.exists():
            print(f"Using predefined splits from: {split_json_path}")
            is_pre_split = True
            fold_iterator = iter_predefined_folds(
                split_json_path=split_json_path,
                all_data=all_data,
                image_key=cfg.data.image_key,
            )
        else:
            if split_json_path is None:
                print("No split_json_path provided. Falling back to online KFold split.")
            else:
                print(
                    f"split_json_path does not exist: {split_json_path}. "
                    "Falling back to online KFold split."
                )
            fold_iterator = iter_online_folds(
                all_data=all_data,
                n_folds=cfg.exps.n_folds,
                seed=cfg.seed,
            )

    base_exp_name = (
        f"{cfg.mods.name}-{cfg.data.name}-{cfg.exps.comment}"
        if cfg.exps.comment
        else f"{cfg.mods.name}-{cfg.data.name}"
    )

    for fold, train_data_fold, val_data_fold in fold_iterator:
        fold_ckpt_dir = Path(cfg.exps.ckpt_save_dir) / f"{base_exp_name}/fold_{fold}"
        fold_ckpt_dir.mkdir(parents=True, exist_ok=True)
        json_marker_path = fold_ckpt_dir / "fold_info.json"

        is_continue, resume_ckpt_path = check_skip_and_resume(
            json_marker_path, fold_ckpt_dir, fold
        )
        if is_continue:
            continue

        save_fold_json(
            json_marker_path,
            fold,
            train_data_fold,
            val_data_fold,
            cfg.data.image_key,
            cfg.seed if is_pre_split else None,
            status="running",
        )

        model = instantiate(cfg.mods.instance)
        plm = instantiate(cfg.exps.training.plm, model=model)

        train_transform = instantiate(cfg.data.transforms.train, roi=cfg.exps.patch_size)
        val_transform = instantiate(cfg.data.transforms.val)

        train_dataset = CacheDataset(
            data=train_data_fold,
            transform=train_transform,
            runtime_cache="processes",
            cache_rate=cfg.exps.train_dataloader.cache_rate,
        )
        val_dataset = CacheDataset(
            data=val_data_fold,
            transform=val_transform,
            runtime_cache="processes",
        )

        train_dataloader = DataLoader(
            train_dataset,
            batch_size=cfg.exps.train_dataloader.batch_size,
            num_workers=cfg.exps.val_dataloader.num_workers,
            shuffle=True,
            pin_memory=True,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=cfg.exps.val_dataloader.batch_size,
            num_workers=cfg.exps.val_dataloader.num_workers,
            shuffle=False,
            persistent_workers=True,
        )

        run_name = f"{base_exp_name}-fold{fold}"
        monitor = cfg.exps.training.monitor
        callbacks = [
            ModelCheckpoint(
                dirpath=fold_ckpt_dir,
                monitor=monitor,
                save_top_k=1,
                mode="max",
                filename=run_name + "_{epoch}_{" + f"{monitor}" + ":.4f}",
            ),
            ModelCheckpoint(
                dirpath=fold_ckpt_dir,
                filename=run_name + "_{epoch}_{" + f"{monitor}" + ":.4f}" + "_last-validated",
                monitor="epoch",
                mode="max",
                save_top_k=1,
            ),
        ]
        if cfg.exps.training.patience is not None:
            callbacks.append(
                EarlyStopping(
                    monitor=monitor,
                    patience=cfg.exps.training.patience,
                    verbose=True,
                    mode="max",
                )
            )

        wnb_logger = WandbLogger(
            project=cfg.wnb_project,
            offline=True,
            name=run_name,
            group=base_exp_name,
        )

        trainer = pl.Trainer(
            logger=wnb_logger,
            max_epochs=cfg.exps.max_epochs,
            check_val_every_n_epoch=cfg.exps.training.get("check_val_every_n_epoch", 1),
            log_every_n_steps=1,
            callbacks=callbacks,
            precision="16-mixed",
            devices=cfg.exps.device,
        )

        trainer.fit(
            plm,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
            ckpt_path=resume_ckpt_path,
        )

        save_fold_json(
            json_marker_path,
            fold,
            train_data_fold,
            val_data_fold,
            cfg.data.image_key,
            cfg.seed if is_pre_split else None,
            status="success",
        )

        wandb.finish()

        if cfg.exps.run_only_one_folder:
            break


def resolve_split_json_path(cfg):
    split_json_path = cfg.data.get("split_json_path")
    if split_json_path is None:
        return None
    split_json_path = str(split_json_path).strip()
    if not split_json_path:
        return None
    return Path(split_json_path).expanduser()


def iter_folder_split(train_data, val_data):
    """Yields a single fold (Fold 0) when using separate train/val folders."""
    yield 0, train_data, val_data


def iter_online_folds(all_data, n_folds, seed):
    kf = KFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=seed,
    )
    for fold, (train_indices, val_indices) in enumerate(kf.split(all_data)):
        train_data_fold = [all_data[i] for i in train_indices]
        val_data_fold = [all_data[i] for i in val_indices]
        yield fold, train_data_fold, val_data_fold


def iter_predefined_folds(split_json_path, all_data, image_key):
    with open(split_json_path, "r", encoding="utf-8") as f:
        predefined_splits = json.load(f)

    if not isinstance(predefined_splits, list):
        raise ValueError(
            f"Expected split JSON to be a list, got {type(predefined_splits)}: {split_json_path}"
        )

    data_lookup = build_data_lookup(all_data, image_key)
    for fold, split_info in enumerate(predefined_splits):
        if not isinstance(split_info, dict):
            raise ValueError(
                f"Fold {fold} split info must be a dict, got {type(split_info)}"
            )

        train_keys = split_info.get("train", [])
        val_keys = split_info.get("val", [])
        if not isinstance(train_keys, list) or not isinstance(val_keys, list):
            raise ValueError(
                f"Fold {fold} expects list fields 'train' and 'val' in split JSON."
            )

        train_data_fold = resolve_fold_data(train_keys, data_lookup, "Train")
        val_data_fold = resolve_fold_data(val_keys, data_lookup, "Val")

        if len(train_data_fold) == 0 or len(val_data_fold) == 0:
            raise RuntimeError(
                f"Fold {fold}: No data found matching keys in split JSON. "
                "Check filename formatting and key conventions."
            )

        yield fold, train_data_fold, val_data_fold


def build_data_lookup(all_data, image_key):
    data_lookup = {}
    for item in all_data:
        path_str = item[image_key]
        keys = get_possible_keys_from_path(path_str)
        for key in keys:
            data_lookup[key] = item
    return data_lookup


def resolve_fold_data(keys, data_lookup, split_name):
    fold_data = []
    for key in keys:
        item = data_lookup.get(key)
        if item is None:
            print(f"Warning: {split_name} key '{key}' in split JSON not found.")
            continue
        fold_data.append(item)
    return fold_data


def get_possible_keys_from_path(path_str):
    p = Path(path_str)
    name = p.name
    stem = p.stem
    no_nii = name.replace(".nii.gz", "") if name.endswith(".nii.gz") else stem
    return {name, stem, no_nii}


def check_skip_and_resume(json_path: Path, fold_ckpt_dir: Path, fold: int):
    is_continue = False
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                info = json.load(f)
            if info.get("status") == "success":
                print(f"Fold {fold} info.json marks 'success'. Skipping.")
                is_continue = True
                return is_continue, None
            print(
                f"Fold {fold} info.json exists but status is '{info.get('status')}'. "
                "Will attempt resume."
            )
        except Exception as e:
            print(f"Error reading {json_path}: {e}. Will verify checkpoints manually.")

    resume_ckpt_path = None
    if fold_ckpt_dir.is_dir():
        ckpt_pattern = str(fold_ckpt_dir / "*_last-validated.ckpt")
        last_ckpt_files = glob.glob(ckpt_pattern)
        if last_ckpt_files:
            resume_ckpt_path = last_ckpt_files[0]
            print(f"Found checkpoint, resuming Fold {fold} from: {resume_ckpt_path}")
        else:
            print(
                f"Checkpoint directory {fold_ckpt_dir} exists, but no "
                "'..._last-validated.ckpt' found."
            )
            print(f"Starting Fold {fold} from scratch.")
    else:
        print(f"No checkpoint directory found for Fold {fold}. Starting from scratch.")
    return is_continue, resume_ckpt_path


def save_fold_json(json_path, fold, train_data, val_data, image_key, seed, status="running"):
    train_files = [Path(item[image_key]).name for item in train_data]
    val_files = [Path(item[image_key]).name for item in val_data]

    info = {
        "fold": fold,
        "status": status,
        "timestamp": str(datetime.datetime.now()),
        "split_info": {
            "n_train": len(train_files),
            "n_val": len(val_files),
            "train_filenames": train_files,
            "val_filenames": val_files,
            "seed": str(seed) if seed is not None else 'None',
        },
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4)
    print(f"Fold {fold} info saved to {json_path} with status: {status}")


if __name__ == "__main__":
    main()