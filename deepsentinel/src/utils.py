import base64
import io
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib.axes import Axes
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from PIL import Image


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += value * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    abs_diffs = np.abs(fpr - fnr)
    idx = np.argmin(abs_diffs)
    return float((fpr[idx] + fnr[idx]) / 2.0)


def compute_metrics(
    y_true: List[int],
    y_pred_probs: List[float],
    y_pred_labels: List[int],
) -> Dict[str, float]:
    y_true_arr = np.array(y_true)
    y_prob_arr = np.array(y_pred_probs)
    y_pred_arr = np.array(y_pred_labels)
    accuracy = float(np.mean(y_true_arr == y_pred_arr))
    precision = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(
        2 * precision * recall / (precision + recall + 1e-12)
        if precision + recall > 0
        else 0.0
    )
    auc_score = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0
    eer = float(compute_eer(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0
    ap = float(average_precision_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc_score,
        "eer": eer,
        "ap": ap,
    }


def save_checkpoint(state: Dict[str, Any], filepath: str, is_best: bool = False) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)
    if is_best:
        best_path = os.path.join(os.path.dirname(filepath), "best_model.pth")
        torch.save(state, best_path)


def load_checkpoint(filepath: str, model: torch.nn.Module, optimizer: Optional[optim.Optimizer] = None) -> Dict[str, Any]:
    checkpoint = torch.load(filepath, map_location=torch.device("cpu"))
    model.load_state_dict(checkpoint["model_state"], strict=False)
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


def plot_roc_curve(y_true: List[int], y_pred_probs: List[float], save_path: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc_score(y_true, y_pred_probs):.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    save_path: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45)
    plt.yticks(ticks, class_names)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


class WarmupCosineScheduler(optim.lr_scheduler._LRScheduler):
    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_epochs: int,
        max_epochs: int,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if self.last_epoch < self.warmup_epochs:
            factor = float(self.last_epoch + 1) / float(max(1, self.warmup_epochs))
        else:
            progress = float(self.last_epoch - self.warmup_epochs) / float(
                max(1, self.max_epochs - self.warmup_epochs)
            )
            factor = 0.5 * (1.0 + np.cos(np.pi * progress))
        return [base_lr * factor for base_lr in self.base_lrs]


def inference_preprocess(image_bytes: bytes, config: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    import torchvision.transforms as T
    from src.transforms import FrequencyTransform

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    size = config["data"]["image_size"]
    transform = T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    rgb_tensor = transform(image).unsqueeze(0)
    freq_tensor = FrequencyTransform(size)(rgb_tensor.squeeze(0)).unsqueeze(0)
    return rgb_tensor, freq_tensor


def image_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
    buffered = io.BytesIO()
    image.save(buffered, format=fmt)
    encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return encoded
