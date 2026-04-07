import base64
import io
import os

import pytest
import torch
from PIL import Image

from src.models.classification_head import FocalLoss, MultiTaskClassificationHead
from src.models.dual_branch import DualBranchDetector
from src.transforms import FrequencyTransform
from src.utils import set_seed
from api.app import app, load_model


def test_frequency_transform():
    tensor = torch.rand(3, 224, 224)
    transform = FrequencyTransform(image_size=224)
    output = transform(tensor)
    assert output.shape == (12, 224, 224)
    assert torch.isfinite(output).all()


def test_dual_branch_forward():
    model = DualBranchDetector(pretrained=False)
    rgb = torch.rand(2, 3, 224, 224)
    freq = torch.rand(2, 12, 224, 224)
    output = model(rgb, freq)
    assert output.shape == (2, 256)


def test_multitask_head():
    head = MultiTaskClassificationHead()
    features = torch.rand(2, 256)
    outputs = head(features)
    assert "binary_logits" in outputs and "manipulation_logits" in outputs
    assert outputs["binary_logits"].shape == (2, 2)
    assert outputs["manipulation_logits"].shape == (2, 6)


def test_focal_loss():
    loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
    inputs = torch.rand(4, 2)
    targets = torch.tensor([0, 1, 1, 0])
    loss = loss_fn(inputs, targets)
    assert loss.item() > 0


def test_dataset_loading():
    csv_path = os.path.join("data", "splits", "test.csv")
    if not os.path.exists(csv_path):
        pytest.skip("Test split not available")
    from src.dataset import DeepSentinelDataset

    dataset = DeepSentinelDataset(csv_file=csv_path)
    sample = dataset[0]
    assert "rgb_image" in sample and "freq_image" in sample
    assert sample["rgb_image"].ndim == 3
    assert sample["freq_image"].shape[0] == 12


def test_api_health():
    load_model()
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "ok"


def test_api_predict():
    load_model()
    client = app.test_client()
    image = Image.new("RGB", (224, 224), color=(128, 128, 128))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    data = {"image": (buffer, "test.png")}
    response = client.post("/predict", content_type="multipart/form-data", data=data)
    assert response.status_code in (200, 400)
    if response.status_code == 200:
        payload = response.get_json()
        assert "prediction" in payload
        assert "confidence" in payload
        assert "gradcam_image" in payload
        assert "ela_image" in payload
