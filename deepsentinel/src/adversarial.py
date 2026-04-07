import os
import sys
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from src.dataset import DeepSentinelDataset
from src.models.classification_head import MultiTaskClassificationHead
from src.models.dual_branch import DualBranchDetector
from src.utils import set_seed


class AdversarialTester:
    def __init__(self, model: nn.Module, head: nn.Module) -> None:
        set_seed(42)
        self.model = model.eval()
        self.head = head.eval()
        self.device = next(model.parameters()).device

    def fgsm_attack(self, images: torch.Tensor, labels: torch.Tensor, epsilon: float) -> torch.Tensor:
        images = images.clone().detach().to(self.device)
        labels = labels.to(self.device)
        images.requires_grad = True
        outputs = self.head(self.model(images, images))
        loss = F.cross_entropy(outputs["binary_logits"], labels)
        self.model.zero_grad()
        self.head.zero_grad()
        loss.backward()
        perturbation = epsilon * images.grad.sign()
        adv_images = torch.clamp(images + perturbation, 0, 1)
        return adv_images.detach()

    def pgd_attack(self, images: torch.Tensor, labels: torch.Tensor, epsilon: float, steps: int, alpha: float) -> torch.Tensor:
        images_orig = images.clone().detach().to(self.device)
        adv_images = images_orig.clone().detach()
        adv_images.requires_grad = True
        for _ in range(steps):
            outputs = self.head(self.model(adv_images, adv_images))
            loss = F.cross_entropy(outputs["binary_logits"], labels.to(self.device))
            self.model.zero_grad()
            self.head.zero_grad()
            loss.backward()
            with torch.no_grad():
                adv_images = adv_images + alpha * adv_images.grad.sign()
                perturbation = torch.clamp(adv_images - images_orig, min=-epsilon, max=epsilon)
                adv_images = torch.clamp(images_orig + perturbation, 0, 1)
            adv_images.requires_grad = True
        return adv_images.detach()

    def evaluate_robustness(
        self,
        dataloader: torch.utils.data.DataLoader,
        epsilons: List[float] = [0.01, 0.03, 0.05, 0.1],
    ) -> Dict[float, Dict[str, float]]:
        results: Dict[float, Dict[str, float]] = {}
        clean_accuracy = self._evaluate_accuracy(dataloader)
        for eps in epsilons:
            fgsm_acc = self._evaluate_attack(dataloader, attack="fgsm", epsilon=eps)
            pgd_acc = self._evaluate_attack(dataloader, attack="pgd", epsilon=eps)
            results[eps] = {
                "clean_acc": clean_accuracy,
                "fgsm_acc": fgsm_acc,
                "pgd_acc": pgd_acc,
                "fgsm_drop": clean_accuracy - fgsm_acc,
                "pgd_drop": clean_accuracy - pgd_acc,
            }
        return results

    def _evaluate_attack(self, dataloader: torch.utils.data.DataLoader, attack: str, epsilon: float) -> float:
        correct = 0
        total = 0
        for batch in dataloader:
            rgb_images = batch["rgb_image"].to(self.device)
            labels = batch["label"].to(self.device)
            if attack == "fgsm":
                adv_images = self.fgsm_attack(rgb_images, labels, epsilon)
            else:
                adv_images = self.pgd_attack(rgb_images, labels, epsilon, steps=10, alpha=epsilon / 4)
            outputs = self.head(self.model(adv_images, adv_images))
            preds = outputs["binary_logits"].argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        return float(correct / max(total, 1))

    def _evaluate_accuracy(self, dataloader: torch.utils.data.DataLoader) -> float:
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in dataloader:
                outputs = self.head(self.model(batch["rgb_image"].to(self.device), batch["freq_image"].to(self.device)))
                preds = outputs["binary_logits"].argmax(dim=1)
                labels = batch["label"].to(self.device)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return float(correct / max(total, 1))

    def plot_robustness_curve(self, results: Dict[float, Dict[str, float]], save_path: str) -> None:
        import matplotlib.pyplot as plt

        eps = sorted(results.keys())
        fgsm_vals = [results[e]["fgsm_acc"] for e in eps]
        pgd_vals = [results[e]["pgd_acc"] for e in eps]
        plt.figure(figsize=(6, 5))
        plt.plot(eps, fgsm_vals, label="FGSM")
        plt.plot(eps, pgd_vals, label="PGD")
        plt.xlabel("Epsilon")
        plt.ylabel("Accuracy")
        plt.title("Adversarial Robustness")
        plt.legend()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

    def jpeg_compression_robustness(
        self,
        dataloader: torch.utils.data.DataLoader,
        qualities: List[int] = [40, 60, 80, 95],
    ) -> Dict[int, float]:
        results: Dict[int, float] = {}
        for q in qualities:
            correct = 0
            total = 0
            for batch in dataloader:
                images = batch["rgb_image"].cpu().numpy()
                compressed = []
                for img in images:
                    np_img = np.transpose(img, (1, 2, 0))
                    np_img = np.clip((np_img * 255.0), 0, 255).astype(np.uint8)
                    is_success, enc = cv2.imencode(".jpg", cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
                    decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                    decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    compressed.append(torch.tensor(np.transpose(decoded, (2, 0, 1)), dtype=torch.float32))
                compressed = torch.stack(compressed).to(self.device)
                outputs = self.head(self.model(compressed, compressed))
                preds = outputs["binary_logits"].argmax(dim=1)
                labels = batch["label"].to(self.device)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
            results[q] = float(correct / max(total, 1))
        return results

    def noise_robustness(
        self,
        dataloader: torch.utils.data.DataLoader,
        sigmas: List[float] = [0.01, 0.05, 0.1],
    ) -> Dict[float, float]:
        results: Dict[float, float] = {}
        for sigma in sigmas:
            correct = 0
            total = 0
            for batch in dataloader:
                images = batch["rgb_image"].to(self.device)
                noisy = images + torch.randn_like(images) * sigma
                noisy = torch.clamp(noisy, 0.0, 1.0)
                outputs = self.head(self.model(noisy, noisy))
                preds = outputs["binary_logits"].argmax(dim=1)
                labels = batch["label"].to(self.device)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
            results[sigma] = float(correct / max(total, 1))
        return results
