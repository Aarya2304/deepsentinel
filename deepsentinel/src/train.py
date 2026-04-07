import argparse
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from tqdm import tqdm
import yaml

from src.dataset import get_dataloaders
from src.models.classification_head import MultiTaskClassificationHead, MultiTaskLoss
from src.models.dual_branch import DualBranchDetector
from src.utils import (
    AverageMeter,
    WarmupCosineScheduler,
    compute_metrics,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepSentinel training")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _to_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    if value is None:
        return default
    return float(value)


def _to_int(value: Any, default: int = 0) -> int:
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return default
    if value is None:
        return default
    return int(value)


def sanitize_config(config: Dict[str, Any]) -> Dict[str, Any]:
    config["training"]["lr"] = _to_float(config["training"].get("lr", 1e-4), 1e-4)
    config["training"]["weight_decay"] = _to_float(config["training"].get("weight_decay", 0.0), 0.0)
    config["training"]["warmup_epochs"] = _to_int(config["training"].get("warmup_epochs", 0), 0)
    config["training"]["epochs"] = _to_int(config["training"].get("epochs", 10), 10)
    config["training"]["patience"] = _to_int(config["training"].get("patience", 10), 10)
    config["training"]["mixup_alpha"] = _to_float(config["training"].get("mixup_alpha", 0.0), 0.0)
    config["training"]["label_smoothing"] = _to_float(config["training"].get("label_smoothing", 0.0), 0.0)
    config["data"]["batch_size"] = _to_int(config["data"].get("batch_size", 32), 32)
    config["data"]["num_workers"] = _to_int(config["data"].get("num_workers", 4), 4)
    config["data"]["image_size"] = _to_int(config["data"].get("image_size", 224), 224)
    return config


def setup_wandb(config: Dict[str, Any]) -> None:
    if config.get("wandb", {}).get("enabled", False):
        wandb.init(project=config["wandb"]["project"], config=config)


def mixup_data(
    x_rgb: torch.Tensor,
    x_freq: torch.Tensor,
    y: torch.Tensor,
    y_manip: torch.Tensor,
    alpha: float = 0.4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    if alpha <= 0:
        return x_rgb, x_freq, y, y, y_manip, y_manip, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x_rgb.size(0)
    index = torch.randperm(batch_size).to(x_rgb.device)
    mixed_rgb = lam * x_rgb + (1 - lam) * x_rgb[index, :]
    mixed_freq = lam * x_freq + (1 - lam) * x_freq[index, :]
    y_a, y_b = y, y[index]
    manip_a, manip_b = y_manip, y_manip[index]
    return mixed_rgb, mixed_freq, y_a, y_b, manip_a, manip_b, lam


def smooth_labels(labels: torch.Tensor, smoothing: float = 0.1, num_classes: int = 2) -> torch.Tensor:
    confidence = 1.0 - smoothing
    low = smoothing / (num_classes - 1)
    one_hot = torch.zeros(labels.size(0), num_classes, device=labels.device)
    one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
    return one_hot * confidence + low * (1 - one_hot)


class Trainer:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        set_seed(42)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.train_loader, self.val_loader, self.test_loader = get_dataloaders(config)
        self.model = DualBranchDetector(pretrained=config["model"]["pretrained"]).to(self.device)
        self.head = MultiTaskClassificationHead(num_binary=config["model"]["num_classes"], num_manipulation=6).to(self.device)
        self.criterion = MultiTaskLoss(
            binary_weight=1.0,
            manipulation_weight=0.5,
            alpha=config["loss"]["alpha"],
            gamma=config["loss"]["gamma"],
            label_smoothing=config["training"].get("label_smoothing", 0.0),
        )
        self.optimizer = optim.AdamW(
            list(self.model.parameters()) + list(self.head.parameters()),
            lr=config["training"]["lr"],
            weight_decay=config["training"]["weight_decay"],
        )
        self.scheduler = WarmupCosineScheduler(
            optimizer=self.optimizer,
            warmup_epochs=config["training"]["warmup_epochs"],
            max_epochs=config["training"]["epochs"],
        )
        self.best_val_loss = float("inf")
        self.early_stop_counter = 0
        self.start_epoch = 0
        self.checkpoint_dir = os.path.join("checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        if config.get("wandb", {}).get("enabled", False):
            setup_wandb(config)

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        self.head.train()
        losses = AverageMeter()
        correct = 0
        total = 0
        pbar = tqdm(self.train_loader, desc=f"Train Epoch {epoch}", leave=False)
        for batch in pbar:
            rgb_images = batch["rgb_image"].to(self.device)
            freq_images = batch["freq_image"].to(self.device)
            labels = batch["label"].to(self.device)
            manip_targets = batch["manipulation_type"].to(self.device)
            mixed_rgb, mixed_freq, y_a, y_b, manip_a, manip_b, lam = mixup_data(
                rgb_images,
                freq_images,
                labels,
                manip_targets,
                self.config["training"]["mixup_alpha"],
            )
            outputs = self.head(self.model(mixed_rgb, mixed_freq))
            if lam < 1.0:
                loss_a = self.criterion(outputs, {"label": y_a, "manipulation_type": manip_a})
                loss_b = self.criterion(outputs, {"label": y_b, "manipulation_type": manip_b})
                loss = lam * loss_a + (1 - lam) * loss_b
            else:
                smoothing = self.config["training"].get("label_smoothing", 0.0)
                if smoothing > 0.0:
                    smoothed_labels = smooth_labels(labels, smoothing=smoothing, num_classes=self.config["model"]["num_classes"])
                    loss = self.criterion(outputs, {"label": smoothed_labels, "manipulation_type": manip_targets})
                else:
                    loss = self.criterion(outputs, {"label": labels, "manipulation_type": manip_targets})
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.model.parameters()) + list(self.head.parameters()), max_norm=1.0)
            self.optimizer.step()
            losses.update(loss.item(), rgb_images.size(0))
            predicted = outputs["binary_logits"].argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix(loss=losses.avg, acc=correct / total)
            if self.config.get("wandb", {}).get("enabled", False):
                wandb.log({"train_loss": losses.avg, "train_accuracy": correct / total})
        self.scheduler.step()
        return losses.avg

    def validate(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        self.head.eval()
        losses = AverageMeter()
        y_true = []
        y_probs = []
        y_preds = []
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Validate Epoch {epoch}", leave=False)
            for batch in pbar:
                rgb_images = batch["rgb_image"].to(self.device)
                freq_images = batch["freq_image"].to(self.device)
                labels = batch["label"].to(self.device)
                manip_targets = batch["manipulation_type"].to(self.device)
                outputs = self.head(self.model(rgb_images, freq_images))
                loss = self.criterion(outputs, {"label": labels, "manipulation_type": manip_targets})
                losses.update(loss.item(), rgb_images.size(0))
                probs = torch.softmax(outputs["binary_logits"], dim=1)[:, 1]
                preds = outputs["binary_logits"].argmax(dim=1)
                y_true.extend(labels.cpu().tolist())
                y_probs.extend(probs.cpu().tolist())
                y_preds.extend(preds.cpu().tolist())
                pbar.set_postfix(val_loss=losses.avg)
        metrics = compute_metrics(y_true, y_probs, y_preds)
        metrics["val_loss"] = losses.avg
        if self.config.get("wandb", {}).get("enabled", False):
            wandb.log({
                "val_loss": losses.avg,
                "val_accuracy": metrics["accuracy"],
                "val_auc": metrics["auc"],
                "val_f1": metrics["f1"],
                "val_eer": metrics["eer"],
            })
        return metrics

    def test(self) -> None:
        best_path = os.path.join(self.checkpoint_dir, "best_model.pth")
        if os.path.exists(best_path):
            checkpoint = load_checkpoint(best_path, self.model, self.optimizer)
            if "head_state" in checkpoint:
                self.head.load_state_dict(checkpoint["head_state"], strict=False)
        self.model.eval()
        self.head.eval()
        y_true = []
        y_probs = []
        y_preds = []
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Testing", leave=False):
                rgb_images = batch["rgb_image"].to(self.device)
                freq_images = batch["freq_image"].to(self.device)
                labels = batch["label"].to(self.device)
                outputs = self.head(self.model(rgb_images, freq_images))
                probs = torch.softmax(outputs["binary_logits"], dim=1)[:, 1]
                preds = outputs["binary_logits"].argmax(dim=1)
                y_true.extend(labels.cpu().tolist())
                y_probs.extend(probs.cpu().tolist())
                y_preds.extend(preds.cpu().tolist())
        metrics = compute_metrics(y_true, y_probs, y_preds)
        print("Test Results:")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
        from src.utils import plot_confusion_matrix, plot_roc_curve

        os.makedirs("reports", exist_ok=True)
        plot_roc_curve(y_true, y_probs, os.path.join("reports", "roc_curve.png"))
        plot_confusion_matrix(y_true, y_preds, ["REAL", "FAKE"], os.path.join("reports", "confusion_matrix.png"))

    def run(self) -> None:
        best_loss = float("inf")
        for epoch in range(self.start_epoch, self.config["training"]["epochs"]):
            train_loss = self.train_epoch(epoch)
            val_metrics = self.validate(epoch)
            is_best = val_metrics["val_loss"] < best_loss
            if is_best:
                best_loss = val_metrics["val_loss"]
                self.early_stop_counter = 0
            else:
                self.early_stop_counter += 1
            checkpoint = {
                "epoch": epoch,
                "model_state": self.model.state_dict(),
                "head_state": self.head.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "val_loss": val_metrics["val_loss"],
                "config": self.config,
            }
            save_checkpoint(checkpoint, os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pth"), is_best=is_best)
            if is_best:
                save_checkpoint(checkpoint, os.path.join(self.checkpoint_dir, "best_model.pth"), is_best=False)
            if self.early_stop_counter >= self.config["training"]["patience"]:
                print("Early stopping triggered")
                break
        self.test()


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    config = sanitize_config(load_config(args.config))
    trainer = Trainer(config)
    trainer.run()


if __name__ == "__main__":
    main()
