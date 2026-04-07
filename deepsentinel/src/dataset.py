import csv
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
WORKSPACE_DATASET_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "Dataset"))
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "splits")

if not os.path.exists(DEFAULT_RAW_DIR) and os.path.exists(WORKSPACE_DATASET_DIR):
    DEFAULT_RAW_DIR = WORKSPACE_DATASET_DIR

sys.path.insert(0, PROJECT_ROOT)

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.utils.data as data
import torchvision.transforms.functional as TF
from sklearn.model_selection import StratifiedShuffleSplit
from PIL import Image
import cv2

from src.transforms import ELATransform, FrequencyTransform

MANIPULATION_TYPES = {
    "none": 0,
    "real": 0,
    "deepfake": 1,
    "face2face": 2,
    "faceswap": 3,
    "neuraltextures": 4,
    "ai_generated": 5,
    "fake": 5,
}


def _infer_label_and_type(path_parts: List[str]) -> Tuple[int, int]:
    label = 0
    manipulation_type = 0
    parts = [p.lower() for p in path_parts if p]
    if "fake" in parts or "fakes" in parts or "ai" in parts:
        label = 1
    for key, idx in MANIPULATION_TYPES.items():
        if key in parts:
            manipulation_type = idx
            break
    return label, manipulation_type


class DeepSentinelDataset(data.Dataset):
    def __init__(
        self,
        csv_file: str,
        transforms: Optional[A.Compose] = None,
        frequency_transform: Optional[FrequencyTransform] = None,
    ) -> None:
        self.data = pd.read_csv(csv_file)
        self.transforms = transforms
        self.frequency_transform = frequency_transform or FrequencyTransform()

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.data.iloc[idx]
        image_path = str(row["filepath"])
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Unable to load image at path: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transforms is not None:
            augmented = self.transforms(image=img)
            img = augmented["image"]
        else:
            img = TF.to_tensor(img)
        freq_tensor = self.frequency_transform(img)
        return {
            "rgb_image": img,
            "freq_image": freq_tensor,
            "label": int(row["label"]),
            "manipulation_type": int(row["manipulation_type"]),
            "filepath": image_path,
        }


def _collect_image_records(raw_dir: str) -> List[Dict[str, Any]]:
    records = []
    for root, _, files in os.walk(raw_dir):
        for filename in files:
            if filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                filepath = os.path.join(root, filename)
                rel = os.path.relpath(root, raw_dir)
                parts = rel.split(os.sep)
                label, manipulation_type = _infer_label_and_type(parts)
                records.append(
                    {
                        "filepath": filepath,
                        "label": label,
                        "manipulation_type": manipulation_type,
                    }
                )
    return records


def prepare_splits(raw_dir: str, output_dir: str) -> None:
    records = _collect_image_records(raw_dir)
    if not records:
        raise ValueError(f"No images found in raw directory: {raw_dir}")
    df = pd.DataFrame(records)
    df["stratify_key"] = df["label"].astype(str) + "_" + df["manipulation_type"].astype(str)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_idx, temp_idx = next(splitter.split(df, df["stratify_key"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)
    val_split = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    val_idx, test_idx = next(val_split.split(temp_df, temp_df["stratify_key"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        split_df = split_df.drop(columns=["stratify_key"])
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, f"{split_name}.csv")
        split_df.to_csv(csv_path, index=False)


def _collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    rgb_images = torch.stack([item["rgb_image"] for item in batch])
    freq_images = torch.stack([item["freq_image"] for item in batch])
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    manip_types = torch.tensor([item["manipulation_type"] for item in batch], dtype=torch.long)
    filepaths = [item["filepath"] for item in batch]
    return {
        "rgb_image": rgb_images,
        "freq_image": freq_images,
        "label": labels,
        "manipulation_type": manip_types,
        "filepath": filepaths,
    }


def get_dataloaders(config: Dict[str, Any]) -> Tuple[data.DataLoader, data.DataLoader, data.DataLoader]:
    train_csv = os.path.join(config["data"]["splits_dir"], "train.csv")
    val_csv = os.path.join(config["data"]["splits_dir"], "val.csv")
    test_csv = os.path.join(config["data"]["splits_dir"], "test.csv")
    from src.transforms import get_train_transforms, get_val_transforms

    train_dataset = DeepSentinelDataset(
        csv_file=train_csv,
        transforms=get_train_transforms(config),
        frequency_transform=FrequencyTransform(config["data"]["image_size"]),
    )
    val_dataset = DeepSentinelDataset(
        csv_file=val_csv,
        transforms=get_val_transforms(config),
        frequency_transform=FrequencyTransform(config["data"]["image_size"]),
    )
    test_dataset = DeepSentinelDataset(
        csv_file=test_csv,
        transforms=get_val_transforms(config),
        frequency_transform=FrequencyTransform(config["data"]["image_size"]),
    )
    label_counts = Counter(pd.read_csv(train_csv)["label"].tolist())
    total = sum(label_counts.values())
    class_weights = [total / max(label_counts.get(i, 1), 1) for i in range(2)]
    sample_weights = [class_weights[label] for label in pd.read_csv(train_csv)["label"].tolist()]
    sampler = data.WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = data.DataLoader(
        train_dataset,
        batch_size=config["data"]["batch_size"],
        sampler=sampler,
        num_workers=config["data"]["num_workers"],
        collate_fn=_collate_fn,
        pin_memory=True,
    )
    val_loader = data.DataLoader(
        val_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"],
        collate_fn=_collate_fn,
        pin_memory=True,
    )
    test_loader = data.DataLoader(
        test_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"],
        collate_fn=_collate_fn,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare dataset splits for DeepSentinel")
    parser.add_argument("--prepare", action="store_true", help="Create train/val/test CSV splits")
    parser.add_argument(
        "--raw_dir",
        type=str,
        default=os.environ.get("DEEPSENTINEL_RAW_DIR", DEFAULT_RAW_DIR),
        help="Path to raw dataset directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.environ.get("DEEPSENTINEL_SPLITS_DIR", DEFAULT_OUTPUT_DIR),
        help="Directory to save split CSVs",
    )
    args = parser.parse_args()
    if args.prepare:
        prepare_splits(args.raw_dir, args.output)
        print(f"Saved train/val/test splits to {args.output}")
