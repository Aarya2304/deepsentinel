import base64
import io
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import DeepLiftShap, LayerGradCam
from PIL import Image

try:
    import shap
except ImportError:  # pragma: no cover
    shap = None
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from src.models.dual_branch import DualBranchDetector
from src.models.classification_head import MultiTaskClassificationHead
from src.transforms import ELATransform, FrequencyTransform
from src.utils import image_to_base64, set_seed


class ExplainabilityAnalyzer:
    def __init__(self, model: torch.nn.Module) -> None:
        set_seed(42)
        self.model = model.eval()
        self.device = next(self.model.parameters()).device
        self.gradcam_layer = self._get_target_layer()

    def _get_target_layer(self) -> torch.nn.Module:
        if hasattr(self.model.rgb_branch, "blocks"):
            return self.model.rgb_branch.blocks[-1]
        if hasattr(self.model.rgb_branch, "features"):
            return self.model.rgb_branch.features[-1]
        raise AttributeError("Unable to locate target layer for GradCAM")

    def _preprocess(self, rgb_image: Image.Image, size: int = 224) -> Tuple[torch.Tensor, torch.Tensor]:
        rgb = rgb_image.resize((size, size)).convert("RGB")
        arr = np.asarray(rgb).astype(np.float32) / 255.0
        norm = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        rgb_tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1))).unsqueeze(0).to(self.device).float()
        freq_tensor = FrequencyTransform(size)(rgb_tensor.squeeze(0))
        return rgb_tensor, freq_tensor.unsqueeze(0)

    def gradcam(self, rgb_image: Image.Image, freq_image: Image.Image, target_layer_name: str = "") -> Image.Image:
        rgb_tensor, freq_tensor = self._preprocess(rgb_image)
        gradcam = LayerGradCam(self.model, self.gradcam_layer)
        def forward_func(x_rgb, x_freq):
            return self.model(x_rgb, x_freq)
        attribution = gradcam.attribute((rgb_tensor, freq_tensor), target=None)
        map_rgb = attribution[0].cpu().detach().numpy()[0]
        map_rgb = np.maximum(map_rgb, 0)
        map_rgb = map_rgb / (map_rgb.max() + 1e-8)
        heatmap = cv2.resize(map_rgb, (rgb_image.width, rgb_image.height))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(np.asarray(rgb_image)[:, :, ::-1], 0.6, heatmap, 0.4, 0)
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        return Image.fromarray(overlay)

    def shap_explanation(
        self,
        rgb_image: Image.Image,
        freq_image: Image.Image,
        background_samples: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> np.ndarray:
        if shap is None:
            raise ImportError("shap is required for shap_explanation. Install it with `pip install shap`.")
        rgb_tensor, freq_tensor = self._preprocess(rgb_image)
        if background_samples is None:
            background_samples = (rgb_tensor.clone(), freq_tensor.clone())
        background_rgb, background_freq = background_samples
        explainer = shap.DeepExplainer(self.model, [background_rgb, background_freq])
        shap_values = explainer.shap_values([rgb_tensor, freq_tensor])
        shap_map = np.abs(np.array(shap_values[0])).sum(axis=1)[0]
        shap_map = np.maximum(shap_map, 0)
        shap_map = shap_map / (np.max(shap_map) + 1e-8)
        shap_map = cv2.resize(shap_map, (rgb_image.width, rgb_image.height))
        return shap_map

    def lime_explanation(self, rgb_image: Image.Image, num_samples: int = 1000) -> np.ndarray:
        image = np.asarray(rgb_image.resize((224, 224))).astype(np.float32) / 255.0
        segments = np.zeros(image.shape[:2], dtype=np.int32)
        h, w = image.shape[:2]
        grid_size = 14
        idx = 0
        for y in range(0, h, grid_size):
            for x in range(0, w, grid_size):
                segments[y : y + grid_size, x : x + grid_size] = idx
                idx += 1
        masker = np.ones(image.shape, dtype=np.float32)
        features = []
        predictions = []
        for _ in range(min(num_samples, 200)):
            mask = np.random.randint(0, 2, size=(idx,))
            masked_image = image.copy()
            for seg_val in range(idx):
                if mask[seg_val] == 0:
                    masked_image[segments == seg_val] = 0
            rgb = Image.fromarray((masked_image * 255).astype(np.uint8))
            rgb_tensor, freq_tensor = self._preprocess(rgb)
            with torch.no_grad():
                logits = self.model(rgb_tensor, freq_tensor)
                prob = torch.softmax(logits, dim=1)[0, 1].item()
            features.append(mask)
            predictions.append(prob)
        if not features:
            return np.zeros((224, 224), dtype=np.float32)
        features = np.array(features)
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        model = LinearRegression().fit(features_scaled, predictions)
        weights = model.coef_
        explanation = np.zeros(image.shape[:2], dtype=np.float32)
        for seg_val in range(idx):
            explanation[segments == seg_val] = weights[seg_val]
        explanation = np.maximum(explanation, 0)
        explanation = explanation / (np.max(explanation) + 1e-8)
        return explanation

    def visualize_all(self, image_path: str, save_dir: str) -> None:
        os.makedirs(save_dir, exist_ok=True)
        original = Image.open(image_path).convert("RGB")
        rgb_tensor, freq_tensor = self._preprocess(original)
        gradcam_img = self.gradcam(original, original)
        shap_map = self.shap_explanation(original, original, background_samples=(rgb_tensor, freq_tensor))
        lime_map = self.lime_explanation(original)
        fig, axes = plt.subplots(1, 5, figsize=(24, 5))
        axes[0].imshow(original)
        axes[0].set_title("Original")
        axes[0].axis("off")
        axes[1].imshow(gradcam_img)
        axes[1].set_title("GradCAM")
        axes[1].axis("off")
        axes[2].imshow(shap_map, cmap="inferno")
        axes[2].set_title("SHAP")
        axes[2].axis("off")
        axes[3].imshow(lime_map, cmap="inferno")
        axes[3].set_title("LIME")
        axes[3].axis("off")
        ela_map = ELATransform()(original)
        axes[4].imshow(np.transpose(ela_map.numpy(), (1, 2, 0)))
        axes[4].set_title("ELA")
        axes[4].axis("off")
        save_path = os.path.join(save_dir, "explainability_comparison.png")
        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)


def frequency_forensics_visualization(image_path: str, save_dir: str) -> None:
    os.makedirs(save_dir, exist_ok=True)
    image = Image.open(image_path).convert("RGB")
    arr = np.asarray(image.resize((224, 224))).astype(np.float32)
    dct_map = np.transpose(FrequencyTransform(224)(image).numpy()[:3], (1, 2, 0))
    fft_map = np.transpose(FrequencyTransform(224)(image).numpy()[3:6], (1, 2, 0))
    ela_map = np.transpose(ELATransform(224)(image).numpy(), (1, 2, 0))
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(dct_map)
    axes[1].set_title("DCT Spectrum")
    axes[1].axis("off")
    axes[2].imshow(fft_map)
    axes[2].set_title("FFT Magnitude")
    axes[2].axis("off")
    axes[3].imshow(ela_map, cmap="inferno")
    axes[3].set_title("ELA Map")
    axes[3].axis("off")
    save_path = os.path.join(save_dir, "frequency_forensics.png")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
