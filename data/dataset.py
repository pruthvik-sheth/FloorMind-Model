"""
FloorMind PyTorch Dataset.

Supports two loading modes:
  1. Sidecar mode  — image dir with paired .txt caption files (best quality).
  2. CSV mode      — image dir + metadata CSV from the CubiCasa5K preprocessor.

Both modes fall back to generated prompts if no caption is available.
"""

import logging
from pathlib import Path
from typing import Optional, Dict

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from floormind.utils.image import get_transforms
from floormind.utils.prompt import load_caption_sidecar, build_prompt

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


class FloorPlanDataset(Dataset):
    """
    Dataset for architectural floor plan images.

    Args:
        image_dir: Directory containing floor plan images.
        metadata_file: Optional CSV with a 'description' column (CubiCasa5K format).
        resolution: Target image resolution (square).
        max_samples: Cap on number of samples (useful for quick smoke-tests).
        augment: Apply training augmentation if True.
        split: "train" or "val" — affects augmentation logic.
    """

    def __init__(
        self,
        image_dir: str,
        metadata_file: Optional[str] = None,
        resolution: int = 512,
        max_samples: Optional[int] = None,
        augment: bool = True,
        split: str = "train",
    ):
        self.image_dir = Path(image_dir)
        self.resolution = resolution
        self.split = split
        self.augment = augment and split == "train"

        # Collect valid images (with or without sidecars)
        all_images = sorted(
            p for p in self.image_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )

        # Validate — skip corrupted files
        self.images = []
        for img_path in all_images:
            try:
                with Image.open(img_path) as img:
                    img.verify()
                self.images.append(img_path)
            except Exception as e:
                logger.warning(f"Skipping corrupted image {img_path.name}: {e}")

        if max_samples:
            self.images = self.images[:max_samples]

        # Load metadata CSV if provided
        self.metadata: Optional[pd.DataFrame] = None
        if metadata_file and Path(metadata_file).exists():
            try:
                self.metadata = pd.read_csv(metadata_file)
                logger.info(f"Metadata loaded: {len(self.metadata)} rows from {metadata_file}")
            except Exception as e:
                logger.warning(f"Could not load metadata CSV: {e}")

        self.transform = get_transforms(resolution, augment=self.augment)

        logger.info(
            f"Dataset ready | split={split} | images={len(self.images)} | "
            f"resolution={resolution} | augment={self.augment}"
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict:
        img_path = self.images[idx]

        # Load image
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            logger.warning(f"Failed to open {img_path.name}: {e} — using blank image")
            image = Image.new("RGB", (self.resolution, self.resolution), "white")

        image = self.transform(image)

        # Resolve caption: sidecar > metadata CSV > generated
        caption = load_caption_sidecar(str(img_path))
        if caption is None:
            metadata_row = None
            if self.metadata is not None and idx < len(self.metadata):
                metadata_row = self.metadata.iloc[idx].to_dict()
            caption = build_prompt(metadata=metadata_row, index=idx)

        return {
            "image": image,
            "text": caption,
            "path": str(img_path),
        }
