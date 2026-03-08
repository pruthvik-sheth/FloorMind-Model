#!/usr/bin/env python3
"""
FloorMind Evaluation Entry Point.
Generates validation images from a saved model/checkpoint.

Usage:
    python evaluate.py --model experiments/sdxl_lora/final_model
    python evaluate.py --model experiments/sdxl_lora/best_model/unet_lora \
                       --base stabilityai/stable-diffusion-xl-base-1.0
"""

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_PROMPTS = [
    "architectural floor plan, modern studio apartment with open kitchen, detailed blueprint",
    "architectural floor plan, two bedroom house with garage, professional architectural drawing",
    "architectural floor plan, luxury penthouse with balcony and living room, clean lines",
    "architectural floor plan, contemporary office space with meeting rooms, accurate proportions",
    "architectural floor plan, three bedroom family home with dining room and laundry, blueprint style",
]


def main():
    parser = argparse.ArgumentParser(description="FloorMind Evaluation")
    parser.add_argument("--model", required=True, help="Path to full model pipeline or LoRA adapter")
    parser.add_argument("--base", default=None,
                        help="Base model HF ID (required if --model is a LoRA adapter)")
    parser.add_argument("--output", default=None,
                        help="Output directory (default: same dir as --model/eval/)")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    model_path = Path(args.model)
    output_dir = Path(args.output) if args.output else model_path / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    from floormind.pipeline import FloorPlanPipeline

    pipe = FloorPlanPipeline()

    # If it looks like a LoRA dir (has adapter_config.json), treat as LoRA
    is_lora = (model_path / "adapter_config.json").exists()
    if is_lora:
        if not args.base:
            logger.error("LoRA adapter detected. Provide --base <HF model ID>")
            return
        loaded = pipe.load(args.base, lora_path=str(model_path), force_cpu=args.cpu)
    else:
        loaded = pipe.load(str(model_path), force_cpu=args.cpu)

    if not loaded:
        logger.error("Failed to load model.")
        return

    logger.info(f"Generating {len(DEFAULT_PROMPTS)} eval images → {output_dir}")

    for i, prompt in enumerate(DEFAULT_PROMPTS):
        logger.info(f"[{i+1}/{len(DEFAULT_PROMPTS)}] {prompt[:70]}...")
        image = pipe.generate(
            prompt=prompt,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            seed=args.seed,
        )
        fname = output_dir / f"eval_{i+1:02d}.png"
        image.save(fname)

    pipe.unload()

    # Save prompt list alongside images
    with open(output_dir / "prompts.txt", "w") as f:
        for i, p in enumerate(DEFAULT_PROMPTS):
            f.write(f"{i+1}. {p}\n")

    logger.info(f"Evaluation complete. Results in: {output_dir}")


if __name__ == "__main__":
    main()
