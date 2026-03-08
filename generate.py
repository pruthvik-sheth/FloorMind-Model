#!/usr/bin/env python3
"""
FloorMind Image Generation Entry Point.

Usage:
    # From a trained full pipeline
    python generate.py --model experiments/sdxl_lora/final_model \
                       --prompt "modern 2 bedroom apartment with open kitchen"

    # From base model + LoRA adapter
    python generate.py --model stabilityai/stable-diffusion-xl-base-1.0 \
                       --lora experiments/sdxl_lora/best_model/unet_lora \
                       --prompt "luxury penthouse floor plan with balcony"

    # Batch generation from a text file of prompts
    python generate.py --model experiments/sdxl_lora/final_model \
                       --prompts-file prompts.txt \
                       --output output/batch_01
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="FloorMind Floor Plan Generator")
    parser.add_argument("--model", required=True, help="Path to model or HuggingFace model ID")
    parser.add_argument("--lora", default=None, help="Path to LoRA adapter (optional)")
    parser.add_argument("--prompt", default=None, help="Single prompt")
    parser.add_argument("--prompts-file", default=None, help="Text file with one prompt per line")
    parser.add_argument("--output", default="output", help="Output directory (default: output/)")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cpu", action="store_true", help="Force CPU mode")
    args = parser.parse_args()

    if not args.prompt and not args.prompts_file:
        parser.error("Provide --prompt or --prompts-file")

    # Collect prompts
    prompts = []
    if args.prompt:
        prompts.append(args.prompt)
    if args.prompts_file:
        with open(args.prompts_file) as f:
            prompts.extend(line.strip() for line in f if line.strip())

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    from floormind.pipeline import FloorPlanPipeline

    pipe = FloorPlanPipeline()
    loaded = pipe.load(args.model, lora_path=args.lora, force_cpu=args.cpu)
    if not loaded:
        logger.error("Failed to load model. Exiting.")
        sys.exit(1)

    logger.info(f"Generating {len(prompts)} image(s) → {output_dir}")

    for i, prompt in enumerate(prompts):
        logger.info(f"[{i+1}/{len(prompts)}] {prompt[:80]}")
        image = pipe.generate(
            prompt=prompt,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            seed=args.seed,
        )
        fname = output_dir / f"sample_{i+1:04d}.png"
        image.save(fname)
        logger.info(f"Saved: {fname}")

    pipe.unload()
    logger.info("Done.")


if __name__ == "__main__":
    main()
