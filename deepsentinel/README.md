# DeepSentinel: Multi-Modal AI-Generated & Manipulated Image Detection System

DeepSentinel is a production-style forensic AI project for detecting AI-generated imagery and manipulated faces using a dual-branch multi-modal deep learning architecture. The system combines spatial RGB analysis with frequency-domain and ELA forensic features, includes explainability, adversarial robustness evaluation, and a Flask dashboard for image prediction.

## Architecture

- Dual-branch model:
  - EfficientNet-B4 RGB backbone
  - Custom frequency branch with DCT/FFT/ELA input
  - Cross-attention fusion with SE gating
  - Multi-task classification head for real/fake and manipulation type
- Explainability: GradCAM, SHAP, LIME-style analysis, frequency forensics
- Robustness: adversarial FGSM/PGD evaluation, JPEG and noise testing
- API: Flask web dashboard with image upload, prediction, and visualizations

## Folder Structure

```
deepsentinel/
├── api/
│   ├── app.py
│   └── templates/index.html
├── configs/config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── notebooks/eda.ipynb
├── requirements.txt
├── README.md
├── src/
│   ├── adversarial.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── explainability.py
│   ├── models/
│   ├── train.py
│   ├── transforms.py
│   └── utils.py
└── tests/test_model.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Data Preparation

Place your dataset files under `data/raw/` following the supported structures:
- `data/raw/ff++/{real,fake}/{manipulation_type}/`
- `data/raw/cifake/{REAL,FAKE}/`
- `data/raw/wilddeepfake/{real,fake}/`

If your dataset is stored in the workspace root as `Dataset/`, the script will automatically detect it if `data/raw/` is absent. Otherwise, run:

```bash
python src/dataset.py --prepare --raw_dir ../Dataset --output data/splits
```

The script also supports environment overrides:

```bash
set DEEPSENTINEL_RAW_DIR=../Dataset
set DEEPSENTINEL_SPLITS_DIR=data/splits
python src/dataset.py --prepare
```

## Training

```bash
python src/train.py --config configs/config.yaml
```

## Evaluation

```bash
python src/evaluate.py --checkpoint checkpoints/best_model.pth
```

## Running the Web App

```bash
python api/app.py
```

Open `http://localhost:5000` in your browser.

## Testing

```bash
pytest tests/
```

## Expected Results

| Metric | Expected Range |
|---|---|
| AUC | 0.95+ |
| F1 | 0.93+ |
| Accuracy | 0.94+ |

## Explainability

The system includes:
- GradCAM visualizations for model attention
- SHAP attribution maps for pixel-level importance
- LIME-style interpretable region explanation
- Frequency forensics views (DCT, FFT, ELA)

## Adversarial Robustness

The project evaluates robustness across:
- FGSM and PGD attacks
- JPEG compression quality degradation
- Gaussian noise perturbations

## Notes

- All preprocessing and model inference are consistent between training and API usage.
- Paths are configured through `configs/config.yaml`.
- The project uses `torch.device('cuda' if torch.cuda.is_available() else 'cpu')` everywhere.
