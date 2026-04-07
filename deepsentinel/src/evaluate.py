import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.calibration import calibration_curve

from src.dataset import DeepSentinelDataset
from src.models.classification_head import MultiTaskClassificationHead
from src.models.dual_branch import DualBranchDetector
from src.utils import compute_metrics, load_checkpoint, plot_roc_curve, save_checkpoint, set_seed


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


from src.transforms import get_val_transforms, FrequencyTransform


def _get_loader(csv_file: str, config: Dict[str, Any]) -> torch.utils.data.DataLoader:
    dataset = DeepSentinelDataset(
        csv_file=csv_file,
        transforms=get_val_transforms(config),
        frequency_transform=FrequencyTransform(config["data"]["image_size"]),
    )
    return torch.utils.data.DataLoader(dataset, batch_size=config["data"]["batch_size"], shuffle=False, num_workers=config["data"]["num_workers"])


class ModelEvaluator:
    def __init__(self, checkpoint_path: str, config: Dict[str, Any]) -> None:
        set_seed(42)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = config
        self.model = DualBranchDetector(pretrained=config["model"]["pretrained"]).to(self.device)
        self.head = MultiTaskClassificationHead(num_binary=config["model"]["num_classes"], num_manipulation=6).to(self.device)
        self._load_checkpoint(checkpoint_path)

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        checkpoint = load_checkpoint(checkpoint_path, self.model)
        if "head_state" in checkpoint:
            self.head.load_state_dict(checkpoint["head_state"], strict=False)

    def evaluate_dataset(self, dataloader: torch.utils.data.DataLoader) -> Dict[str, Any]:
        self.model.eval()
        self.head.eval()
        y_true = []
        y_probs = []
        y_preds = []
        y_types = []
        with torch.no_grad():
            for batch in dataloader:
                rgb_images = batch["rgb_image"].to(self.device)
                freq_images = batch["freq_image"].to(self.device)
                labels = batch["label"].to(self.device)
                types = batch["manipulation_type"].to(self.device)
                outputs = self.head(self.model(rgb_images, freq_images))
                probs = torch.softmax(outputs["binary_logits"], dim=1)[:, 1]
                preds = outputs["binary_logits"].argmax(dim=1)
                y_true.extend(labels.cpu().tolist())
                y_probs.extend(probs.cpu().tolist())
                y_preds.extend(preds.cpu().tolist())
                y_types.extend(types.cpu().tolist())
        metrics = compute_metrics(y_true, y_probs, y_preds)
        metrics["per_manipulation"] = self.per_manipulation_accuracy(y_true, y_preds, y_types)
        metrics["y_true"] = y_true
        metrics["y_probs"] = y_probs
        return metrics

    def evaluate_cross_dataset(self, dataset_configs: List[Dict[str, str]]) -> Dict[str, Any]:
        results = {}
        for config in dataset_configs:
            if not os.path.exists(config["csv"]):
                continue
            dataloader = _get_loader(config["csv"], self.config)
            results[config["name"]] = self.evaluate_dataset(dataloader)
        return results

    def per_manipulation_accuracy(
        self, y_true: List[int], y_preds: List[int], y_types: List[int]
    ) -> Dict[str, float]:
        df = pd.DataFrame({"label": y_true, "pred": y_preds, "type": y_types})
        breakdown = {}
        for manipulation_type in sorted(df["type"].unique()):
            subset = df[df["type"] == manipulation_type]
            if len(subset) == 0:
                continue
            breakdown[str(manipulation_type)] = float((subset["label"] == subset["pred"]).mean())
        return breakdown

    def plot_calibration_curve(self, y_true: List[int], y_probs: List[float], save_path: str) -> None:
        prob_true, prob_pred = calibration_curve(y_true, y_probs, n_bins=10)
        plt.figure(figsize=(6, 5))
        plt.plot(prob_pred, prob_true, marker="o", linewidth=2)
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("Mean predicted confidence")
        plt.ylabel("Fraction of positives")
        plt.title("Calibration Curve")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()


def generate_report(evaluator: ModelEvaluator, save_dir: str = "reports") -> None:
    os.makedirs(save_dir, exist_ok=True)
    train_csv = os.path.join(evaluator.config["data"]["splits_dir"], "train.csv")
    val_csv = os.path.join(evaluator.config["data"]["splits_dir"], "val.csv")
    test_csv = os.path.join(evaluator.config["data"]["splits_dir"], "test.csv")
    test_loader = _get_loader(test_csv, evaluator.config)
    metrics = evaluator.evaluate_dataset(test_loader)
    html = ["<html><head><meta charset='utf-8'><title>DeepSentinel Report</title></head><body>"]
    html.append("<h1>DeepSentinel Evaluation Report</h1>")
    html.append("<h2>Model Summary</h2>")
    html.append(f"<pre>{evaluator.model}</pre>")
    html.append("<h2>Test Metrics</h2>")
    html.append("<ul>")
    for key in ["accuracy", "precision", "recall", "f1", "auc", "eer", "ap"]:
        html.append(f"<li>{key}: {metrics.get(key, 0.0):.4f}</li>")
    html.append("</ul>")
    html.append("<h2>Manipulation Breakdown</h2>")
    html.append("<ul>")
    for manipulation_type, val in metrics.get("per_manipulation", {}).items():
        html.append(f"<li>Type {manipulation_type}: {val:.4f}</li>")
    html.append("</ul>")
    html.append("<h2>Visualizations</h2>")
    html.append("<img src='roc_curve.png' width='600' />")
    html.append("<img src='calibration_curve.png' width='600' />")
    html.append("</body></html>")
    report_path = os.path.join(save_dir, "evaluation_report.html")
    plot_roc_curve(metrics["y_true"], metrics["y_probs"], os.path.join(save_dir, "roc_curve.png"))
    evaluator.plot_calibration_curve(metrics["y_true"], metrics["y_probs"], os.path.join(save_dir, "calibration_curve.png"))
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(html))


def main() -> None:
    config = load_config("configs/config.yaml")
    evaluator = ModelEvaluator(checkpoint_path="checkpoints/best_model.pth", config=config)
    generate_report(evaluator)


if __name__ == "__main__":
    main()
