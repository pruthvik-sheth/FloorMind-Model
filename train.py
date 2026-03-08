#!/usr/bin/env python3
"""
FloorMind Training Entry Point.

Usage:
    python train.py --config configs/sdxl_lora.yaml
    python train.py --config configs/sd21_lora.yaml
    python train.py --config configs/sd15_lora.yaml

    # Override any config value via CLI:
    python train.py --config configs/sdxl_lora.yaml training.num_epochs=5 data.resolution=512
"""

import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load and merge YAML config (handles 'defaults' key for inheritance)."""
    config_path = Path(config_path)
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Handle simple inheritance via 'defaults' key
    if "defaults" in cfg:
        base_configs = cfg.pop("defaults")
        base_cfg = {}
        for base_name in base_configs:
            base_file = config_path.parent / f"{base_name}.yaml"
            if base_file.exists():
                with open(base_file) as f:
                    base_data = yaml.safe_load(f)
                    base_cfg = deep_merge(base_cfg, base_data)
        cfg = deep_merge(base_cfg, cfg)

    return cfg


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def apply_cli_overrides(cfg: dict, overrides: list) -> dict:
    """Apply dot-notation overrides like training.num_epochs=5."""
    for override in overrides:
        key_path, _, value = override.partition("=")
        keys = key_path.strip().split(".")
        target = cfg
        for k in keys[:-1]:
            target = target.setdefault(k, {})
        # Try to cast value to int/float/bool
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                if value.lower() in ("true", "false"):
                    value = value.lower() == "true"
        target[keys[-1]] = value
    return cfg


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser(description="FloorMind Training")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "overrides", nargs="*",
        help="Config overrides in dot-notation, e.g. training.num_epochs=10"
    )
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)
    if args.overrides:
        cfg = apply_cli_overrides(cfg, args.overrides)

    # Reproducibility
    set_seed(cfg["training"].get("seed", 42))

    # Add file logging
    output_dir = Path(cfg["checkpoint"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_dir / "training.log")
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logging.getLogger().addHandler(file_handler)

    logger.info("=" * 60)
    logger.info("FloorMind Training")
    logger.info("=" * 60)
    logger.info(f"Config: {args.config}")
    logger.info(f"Model: {cfg['model']['name']} ({cfg['model']['type'].upper()})")
    logger.info(f"Output: {cfg['checkpoint']['output_dir']}")

    # ── Imports (deferred so --help is fast) ──────────────────────────────
    from floormind.model import load_sd_components, build_lora_unet, get_dtype
    from floormind.trainer import Trainer
    from data.dataset import FloorPlanDataset

    # ── Resolve dtype ──────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = get_dtype(cfg["training"].get("mixed_precision", "fp32"), device)

    # ── Load model ─────────────────────────────────────────────────────────
    components = load_sd_components(cfg["model"]["name"], cfg["model"]["type"], dtype)
    components["unet"] = build_lora_unet(components["unet"], cfg["lora"])

    # Enable memory optimizations
    if cfg["training"].get("gradient_checkpointing", True):
        components["unet"].enable_gradient_checkpointing()
        logger.info("Gradient checkpointing enabled")

    if cfg["training"].get("use_xformers", False):
        try:
            components["unet"].enable_xformers_memory_efficient_attention()
            logger.info("xFormers enabled")
        except Exception:
            logger.warning("xFormers not available")

    # ── Dataset ────────────────────────────────────────────────────────────
    dataset = FloorPlanDataset(
        image_dir=cfg["data"]["dataset_dir"],
        metadata_file=cfg["data"].get("metadata_file"),
        resolution=cfg["data"]["resolution"],
        max_samples=cfg["data"].get("max_samples"),
        augment=True,
        split="train",
    )

    dataloader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"].get("num_workers", 0),
        pin_memory=cfg["data"].get("pin_memory", False) and torch.cuda.is_available(),
        drop_last=True,
    )

    # ── Train ──────────────────────────────────────────────────────────────
    trainer = Trainer(cfg, components, dataloader)
    total_steps = trainer.train()

    logger.info(f"Done. Total steps: {total_steps}")
    logger.info(f"Final model: {output_dir / 'final_model'}")


if __name__ == "__main__":
    main()
