import io
from typing import Any, Dict, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
from PIL import Image
from scipy.fftpack import dct
from scipy.fftpack import fft2
import torch


def _to_pil(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(image)
    if isinstance(image, torch.Tensor):
        array = image.detach().cpu().numpy()
        if array.ndim == 3:
            array = np.transpose(array, (1, 2, 0))
        array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(array)
    raise ValueError("Unsupported image type for conversion to PIL.Image")


def _normalize_tensor(tensor: np.ndarray) -> np.ndarray:
    tensor = tensor.astype(np.float32)
    min_val = tensor.min()
    max_val = tensor.max()
    if max_val - min_val < 1e-6:
        return np.zeros_like(tensor, dtype=np.float32)
    return (tensor - min_val) / (max_val - min_val)


def _ela_image(image: Image.Image, quality: int = 90) -> np.ndarray:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    compressed = Image.open(buffer).convert("RGB")
    original = image.convert("RGB")
    diff = np.abs(np.asarray(original, dtype=np.int16) - np.asarray(compressed, dtype=np.int16)).astype(np.uint8)
    ela = _normalize_tensor(diff.astype(np.float32) * 16.0)
    return ela


def _dct_magnitude(image: np.ndarray) -> np.ndarray:
    channels = []
    for c in range(3):
        channel = image[:, :, c].astype(np.float32)
        channel_dct = dct(dct(channel.T, norm="ortho").T, norm="ortho")
        channels.append(np.log1p(np.abs(channel_dct)))
    stacked = np.stack(channels, axis=2)
    return _normalize_tensor(stacked)


def _fft_magnitude(image: np.ndarray) -> np.ndarray:
    channels = []
    for c in range(3):
        channel = image[:, :, c].astype(np.float32)
        spectrum = np.abs(fft2(channel))
        channels.append(np.log1p(spectrum))
    stacked = np.stack(channels, axis=2)
    return _normalize_tensor(stacked)


class FrequencyTransform:
    def __init__(self, image_size: int = 224) -> None:
        self.image_size = image_size

    def __call__(self, image: Any) -> torch.Tensor:
        pil_image = _to_pil(image)
        pil_image = pil_image.resize((self.image_size, self.image_size), Image.BILINEAR)
        np_image = np.asarray(pil_image, dtype=np.uint8)
        dct_mag = _dct_magnitude(np_image)
        fft_mag = _fft_magnitude(np_image)
        ela_map = _ela_image(pil_image)
        rgb_norm = np_image.astype(np.float32) / 255.0
        if rgb_norm.ndim == 2:
            rgb_norm = np.stack([rgb_norm] * 3, axis=2)
        combined = np.concatenate([rgb_norm, dct_mag, fft_mag, ela_map], axis=2)
        tensor = torch.from_numpy(np.transpose(combined, (2, 0, 1))).float()
        return tensor


class ELATransform:
    def __init__(self, image_size: int = 224) -> None:
        self.image_size = image_size

    def __call__(self, image: Any) -> torch.Tensor:
        pil_image = _to_pil(image)
        pil_image = pil_image.resize((self.image_size, self.image_size), Image.BILINEAR)
        ela_map = _ela_image(pil_image)
        tensor = torch.from_numpy(np.transpose(ela_map, (2, 0, 1))).float()
        return tensor


def get_train_transforms(config: Dict[str, Any]) -> A.Compose:
    aug = [A.Resize(config["data"]["image_size"], config["data"]["image_size"])]
    if config["augmentation"].get("horizontal_flip", True):
        aug.append(A.HorizontalFlip(p=0.5))
    if config["augmentation"].get("rotation_limit", 0) > 0:
        aug.append(A.Rotate(limit=config["augmentation"]["rotation_limit"], p=0.5))
    aug.append(
        A.ColorJitter(
            brightness=config["augmentation"].get("brightness_limit", 0.2),
            contrast=config["augmentation"].get("contrast_limit", 0.2),
            saturation=config["augmentation"].get("saturation_limit", 0.2),
            hue=config["augmentation"].get("hue_shift_limit", 0.1),
            p=0.5,
        )
    )
    aug.append(A.RandomCrop(config["data"]["image_size"], config["data"]["image_size"], p=1.0))
    aug.append(A.GaussNoise(p=0.4))
    aug.append(
        A.ImageCompression(
            quality_range=(config["augmentation"].get("jpeg_quality_min", 60), config["augmentation"].get("jpeg_quality_max", 95)),
            p=0.5,
        )
    )
    aug.append(A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)))
    aug.append(A.pytorch.ToTensorV2())
    return A.Compose(aug)


def get_val_transforms(config: Dict[str, Any]) -> A.Compose:
    return A.Compose(
        [
            A.Resize(config["data"]["image_size"], config["data"]["image_size"]),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            A.pytorch.ToTensorV2(),
        ]
    )
