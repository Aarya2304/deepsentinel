import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskClassificationHead(nn.Module):
    def __init__(self, num_binary: int = 2, num_manipulation: int = 6) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.binary_head = nn.Linear(128, num_binary)
        self.manipulation_head = nn.Linear(128, num_manipulation)

    def forward(self, x: torch.Tensor) -> dict:
        shared = self.shared(x)
        binary_logits = self.binary_head(shared)
        manipulation_logits = self.manipulation_head(shared)
        return {
            "binary_logits": binary_logits,
            "manipulation_logits": manipulation_logits,
        }


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logpt = F.log_softmax(inputs, dim=1)
        pt = torch.exp(logpt)
        if targets.dtype == torch.long:
            targets_one_hot = F.one_hot(targets, num_classes=inputs.size(1)).float()
        else:
            targets_one_hot = targets.float()
        loss = -targets_one_hot * (1 - pt) ** self.gamma * logpt
        alpha_factor = targets_one_hot * self.alpha + (1 - targets_one_hot) * (1 - self.alpha)
        loss = alpha_factor * loss
        loss = loss.sum(dim=1)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        binary_weight: float = 1.0,
        manipulation_weight: float = 0.5,
        alpha: float = 0.25,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.binary_loss = FocalLoss(alpha=alpha, gamma=gamma)
        self.manipulation_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.binary_weight = binary_weight
        self.manipulation_weight = manipulation_weight

    def forward(self, outputs: dict, targets: dict) -> torch.Tensor:
        binary_loss = self.binary_loss(outputs["binary_logits"], targets["label"])
        manipulation_loss = self.manipulation_loss(outputs["manipulation_logits"], targets["manipulation_type"])
        return binary_loss * self.binary_weight + manipulation_loss * self.manipulation_weight
