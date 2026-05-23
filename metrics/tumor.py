import torch
import numpy as np
from monai.metrics import (
    compute_dice,
    compute_hausdorff_distance,
    compute_iou,
    compute_average_surface_distance
)


class TumorMetrics:
    def __init__(self, include_background=True, sigmoid=True, threshold=0.5):
        self.include_background = include_background
        self.do_sigmoid = sigmoid
        self.threshold = threshold
        self.reset_history()

    def __call__(self, y_pred, y):
        if self.do_sigmoid:
            y_pred = torch.sigmoid(y_pred)

        y_pred_binary = (y_pred > self.threshold).float()

        dice_score = compute_dice(
            y_pred=y_pred_binary,
            y=y,
            include_background=self.include_background
        )
        if not torch.isnan(y_pred_binary).any():
            dice_score = torch.nan_to_num(dice_score, nan=1.0)

        iou_score = compute_iou(
            y_pred=y_pred_binary,
            y=y,
            include_background=self.include_background
        )

        if not torch.isnan(y_pred_binary).any():
            iou_score = torch.nan_to_num(iou_score, nan=1.0)

        hd95_score = compute_hausdorff_distance(
            y_pred=y_pred_binary,
            y=y,
            include_background=self.include_background,
            percentile=95
        )

        asd_score = compute_average_surface_distance(
            y_pred=y_pred_binary,
            y=y,
            include_background=self.include_background,
            symmetric=True
        )

        current_dice = dice_score[0]
        current_iou = iou_score[0]
        current_hd95 = hd95_score[0]
        current_asd = asd_score[0]

        self.dice_history.append(current_dice.cpu().numpy())
        self.iou_history.append(current_iou.cpu().numpy())
        self.hd95_history.append(current_hd95.cpu().numpy())
        self.asd_history.append(current_asd.cpu().numpy())

        metrics_dict = {
            # Dice
            "Dice_WT": current_dice[0].item(),
            "Dice_TC": current_dice[1].item(),
            "Dice_ET": current_dice[2].item(),
            "Dice_Mean": current_dice.mean().item(),
            # IoU
            "IoU_WT": current_iou[0].item(),
            "IoU_TC": current_iou[1].item(),
            "IoU_ET": current_iou[2].item(),
            "IoU_Mean": current_iou.mean().item(),
            # HD95
            "HD95_WT": current_hd95[0].item(),
            "HD95_TC": current_hd95[1].item(),
            "HD95_ET": current_hd95[2].item(),
            "HD95_Mean": current_hd95.mean().item(),
            # ASD
            "ASD_WT": current_asd[0].item(),
            "ASD_TC": current_asd[1].item(),
            "ASD_ET": current_asd[2].item(),
            "ASD_Mean": current_asd.mean().item(),
        }

        return metrics_dict

    def calculate_mean_metrics(self):
        if not self.dice_history:
            return {}


        dice_all = np.stack(self.dice_history)
        iou_all = np.stack(self.iou_history)
        hd95_all = np.stack(self.hd95_history)
        asd_all = np.stack(self.asd_history)


        hd95_all_clean = hd95_all.copy()
        hd95_all_clean[np.isinf(hd95_all_clean)] = np.nan

        asd_all_clean = asd_all.copy()
        asd_all_clean[np.isinf(asd_all_clean)] = np.nan

        metrics_avg = {
            # Dice Avg
            "Dice_WT": np.mean(dice_all[:, 0]),
            "Dice_TC": np.mean(dice_all[:, 1]),
            "Dice_ET": np.mean(dice_all[:, 2]),
            "Dice_Mean": np.mean(dice_all),

            # IoU Avg
            "IoU_WT": np.mean(iou_all[:, 0]),
            "IoU_TC": np.mean(iou_all[:, 1]),
            "IoU_ET": np.mean(iou_all[:, 2]),
            "IoU_Mean": np.mean(iou_all),

            # HD95 Avg (使用 nanmean 忽略 Inf 转换来的 NaN)
            "HD95_WT": np.nanmean(hd95_all_clean[:, 0]),
            "HD95_TC": np.nanmean(hd95_all_clean[:, 1]),
            "HD95_ET": np.nanmean(hd95_all_clean[:, 2]),
            "HD95_Mean": np.nanmean(hd95_all_clean),

            # ASD Avg (同上)
            "ASD_WT": np.nanmean(asd_all_clean[:, 0]),
            "ASD_TC": np.nanmean(asd_all_clean[:, 1]),
            "ASD_ET": np.nanmean(asd_all_clean[:, 2]),
            "ASD_Mean": np.nanmean(asd_all_clean),
        }

        return metrics_avg

    def reset_history(self):
        self.dice_history = []
        self.iou_history = []
        self.hd95_history = []
        self.asd_history = []