# FloorMind Model

Fine-tuning Stable Diffusion to generate architectural floor plans from text prompts.

**Dataset:** CubiCasa5K (5,050 floor plan images)
**Method:** LoRA fine-tuning on SDXL 1.0 / SD 2.1 / SD 1.5
**Input:** Text prompt → **Output:** 512×512 floor plan image

---

## Quickstart

```bash
pip install -r requirements.txt
```

### 1. Get the data
```bash
bash data/scripts/download.sh
python data/scripts/preprocess.py --data-dir data/raw
```

### 2. Train
```bash
# SDXL (best quality, needs A100)
python train.py --config configs/sdxl_lora.yaml

# SD 2.1 (good balance, works on T4)
python train.py --config configs/sd21_lora.yaml

# SD 1.5 (fastest, free Colab)
python train.py --config configs/sd15_lora.yaml

# Override any config value inline
python train.py --config configs/sdxl_lora.yaml training.num_epochs=5
```

### 3. Generate
```bash
python generate.py \
    --model experiments/sdxl_lora/final_model \
    --prompt "modern 2 bedroom apartment with open kitchen and balcony"
```

### 4. Evaluate
```bash
python evaluate.py --model experiments/sdxl_lora/final_model
```

---

## Project Structure

```
FloorMind-Model/
├── configs/                  # Training configs (SDXL, SD 2.1, SD 1.5)
├── data/
│   ├── scripts/              # download.sh, preprocess.py, dataset_manager.py
│   ├── processed/            # Metadata CSVs (already generated)
│   └── dataset.py            # PyTorch Dataset class
├── floormind/                # Core importable package
│   ├── model.py              # LoRA setup, model loading
│   ├── trainer.py            # Unified training loop
│   ├── pipeline.py           # Inference pipeline
│   └── utils/                # Image transforms, prompt engineering
├── notebooks/                # Data exploration & analysis
├── tests/                    # Smoke tests
├── docs/                     # Research notes, prompt testing results
├── experiments/              # Training runs (gitignored)
├── train.py                  # Entry point: training
├── evaluate.py               # Entry point: evaluation
└── generate.py               # Entry point: inference
```

---

## Caption Strategy

The dataset supports two caption modes (auto-detected per image):

1. **Sidecar captions** — place a `.txt` file next to each image with the same name.
   e.g. `floor_001.png` + `floor_001.txt` → best training signal.

2. **Metadata captions** — descriptions auto-generated from CubiCasa5K room annotations
   (room count, type, features). Used as fallback.

---

## Config System

All hyperparameters live in `configs/`. Override anything inline:

```bash
python train.py --config configs/sdxl_lora.yaml \
    training.num_epochs=10 \
    training.batch_size=2 \
    data.resolution=1024
```

Each training run auto-saves its exact config to `experiments/<run>/config.json`
for full reproducibility.
