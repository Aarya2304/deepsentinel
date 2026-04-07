import base64
import io
import os
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import yaml
from captum.attr import LayerGradCam
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from PIL import Image
import torch

from src.models.classification_head import MultiTaskClassificationHead
from src.models.dual_branch import DualBranchDetector
from src.transforms import ELATransform
from src.utils import inference_preprocess, image_to_base64

app = Flask(__name__, template_folder="templates")
CORS(app)

config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml")
if not os.path.exists(config_path):
    config_path = os.path.join("configs", "config.yaml")
with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None
HEAD = None
LABEL_MAP = {0: "REAL", 1: "FAKE"}
MANIPULATION_MAP = {0: "none", 1: "deepfake", 2: "face2face", 3: "faceswap", 4: "neuraltextures", 5: "ai_generated"}


def load_model() -> None:
    global MODEL, HEAD
    MODEL = DualBranchDetector(pretrained=config["model"]["pretrained"]).to(DEVICE)
    HEAD = MultiTaskClassificationHead(num_binary=config["model"]["num_classes"], num_manipulation=6).to(DEVICE)
    checkpoint_path = os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_model.pth")
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join("checkpoints", "best_model.pth")
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        MODEL.load_state_dict(checkpoint.get("model_state", {}), strict=False)
        HEAD.load_state_dict(checkpoint.get("head_state", {}), strict=False)
    MODEL.eval()
    HEAD.eval()


def _encode_image(img: Image.Image) -> str:
    return image_to_base64(img, fmt="PNG")


def _validate_image(file_bytes: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return image


def _predict(image: Image.Image) -> Dict[str, Any]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    rgb_tensor, freq_tensor = inference_preprocess(buffer.getvalue(), config)
    rgb_tensor = rgb_tensor.to(DEVICE)
    freq_tensor = freq_tensor.to(DEVICE)
    with torch.no_grad():
        features = MODEL(rgb_tensor, freq_tensor)
        outputs = HEAD(features)
        probs = torch.softmax(outputs["binary_logits"], dim=1)[0]
        manip_probs = torch.softmax(outputs["manipulation_logits"], dim=1)[0]
        prediction = int(probs.argmax().item())
        manipulation_idx = int(manip_probs.argmax().item())
        confidence = float(probs[prediction].item())
        manipulation_confidence = float(manip_probs[manipulation_idx].item())
    gradcam_img = _generate_gradcam(rgb_tensor, freq_tensor, image)
    ela_img = ELATransform(config["data"]["image_size"])(image)
    ela_img = Image.fromarray((np.transpose(ela_img.numpy(), (1, 2, 0)) * 255).astype("uint8"))
    return {
        "prediction": LABEL_MAP[prediction],
        "confidence": confidence,
        "manipulation_type": MANIPULATION_MAP[manipulation_idx],
        "manipulation_confidence": manipulation_confidence,
        "gradcam_image": _encode_image(gradcam_img),
        "ela_image": _encode_image(ela_img),
    }


def _generate_gradcam(rgb_tensor: torch.Tensor, freq_tensor: torch.Tensor, image: Image.Image) -> Image.Image:
    target_layer = MODEL.rgb_branch.blocks[-1] if hasattr(MODEL.rgb_branch, "blocks") else MODEL.rgb_branch.features[-1]
    gradcam = LayerGradCam(MODEL, target_layer)
    attribution = gradcam.attribute((rgb_tensor, freq_tensor), target=1)
    cam = attribution[0].squeeze(0).detach().cpu().numpy()
    cam = np.maximum(cam, 0)
    cam = cam.mean(axis=0)
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam, (image.width, image.height))
    heatmap = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(np.asarray(image)[:, :, ::-1], 0.6, heatmap, 0.4, 0)
    overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    return Image.fromarray(overlay)


@app.route("/", methods=["GET"])
def index() -> Any:
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health() -> Any:
    return jsonify({"status": "ok", "model_loaded": MODEL is not None})


@app.route("/predict", methods=["POST"])
def predict() -> Any:
    file = request.files.get("image")
    if file is None:
        return jsonify({"error": "No image file provided"}), 400
    if file.content_length and file.content_length > 10 * 1024 * 1024:
        return jsonify({"error": "Image exceeds maximum size of 10MB"}), 400
    try:
        image_bytes = file.read()
        image = _validate_image(image_bytes)
    except Exception as exc:
        return jsonify({"error": f"Invalid image file: {exc}"}), 400
    start = time.time()
    result = _predict(image)
    result["processing_time_ms"] = (time.time() - start) * 1000.0
    return jsonify(result)


@app.route("/batch_predict", methods=["POST"])
def batch_predict() -> Any:
    payload = request.get_json(force=True)
    if not isinstance(payload, list):
        return jsonify({"error": "Batch payload must be a JSON array of base64-encoded images"}), 400
    results: List[Dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, str):
            return jsonify({"error": "Each batch item must be a base64 string"}), 400
        try:
            image_bytes = base64.b64decode(item)
            image = _validate_image(image_bytes)
        except Exception as exc:
            results.append({"error": f"Invalid item: {exc}"})
            continue
        prediction = _predict(image)
        results.append(prediction)
    return jsonify(results)


if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=5000, debug=False)
