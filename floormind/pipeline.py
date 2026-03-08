"""
FloorMind Inference Pipeline.
Loads a trained model (full pipeline or LoRA adapter) and generates floor plan images.
"""

import logging
import os
from pathlib import Path
from typing import Optional, Dict, Any

import torch
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    DPMSolverMultistepScheduler,
    UNet2DConditionModel,
)
from PIL import Image

logger = logging.getLogger(__name__)

try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


class FloorPlanPipeline:
    """
    Unified inference pipeline for FloorMind.
    Handles SD 1.5, SD 2.1, SDXL — full models and LoRA adapters.

    Usage:
        pipe = FloorPlanPipeline()
        pipe.load("experiments/sdxl_lora/final_model")
        image = pipe.generate("modern 2 bedroom apartment floor plan")
    """

    def __init__(self):
        self.pipeline = None
        self.device = "cpu"
        self.model_info: Dict[str, Any] = {}

    def load(
        self,
        model_path: str,
        lora_path: Optional[str] = None,
        force_cpu: bool = False,
    ) -> bool:
        """
        Load a model for inference.

        Args:
            model_path: Path to a full diffusers pipeline directory, or HuggingFace model ID.
            lora_path: Optional path to a saved LoRA adapter (unet_lora dir).
            force_cpu: Force CPU mode (slow but works anywhere).
        """
        if self.pipeline is not None:
            logger.info("Model already loaded")
            return True

        try:
            self.device, dtype = self._pick_device(force_cpu)

            # Detect SDXL by presence of text_encoder_2
            model_path = str(model_path)
            is_sdxl = (
                os.path.exists(os.path.join(model_path, "text_encoder_2"))
                or "xl" in model_path.lower()
            )
            PipelineClass = StableDiffusionXLPipeline if is_sdxl else StableDiffusionPipeline

            logger.info(f"Loading {'SDXL' if is_sdxl else 'SD'} pipeline from: {model_path}")
            self.pipeline = PipelineClass.from_pretrained(
                model_path, torch_dtype=dtype, use_safetensors=True
            )

            # Attach LoRA adapter if provided
            if lora_path and PEFT_AVAILABLE:
                logger.info(f"Attaching LoRA adapter from: {lora_path}")
                self.pipeline.unet = PeftModel.from_pretrained(self.pipeline.unet, lora_path)
                self.pipeline.unet.eval()
            elif lora_path and not PEFT_AVAILABLE:
                logger.warning("PEFT not installed — cannot load LoRA adapter")

            # Use DPM++ scheduler (faster, same quality)
            self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipeline.scheduler.config
            )

            self.pipeline = self.pipeline.to(self.device)
            self._apply_optimizations()

            self.model_info = {
                "is_loaded": True,
                "model_path": model_path,
                "lora_path": lora_path,
                "model_type": "SDXL" if is_sdxl else "SD",
                "device": self.device,
                "dtype": str(dtype),
            }

            logger.info("Pipeline loaded successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to load pipeline: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            self.model_info = {"is_loaded": False, "error": str(e)}
            return False

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "blurry, distorted, low quality, furniture, people, cars",
        width: int = 512,
        height: int = 512,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
    ) -> Image.Image:
        """
        Generate a floor plan image from a text prompt.

        Args:
            prompt: Describe the floor plan (e.g. "modern 2 bedroom apartment with open kitchen").
            negative_prompt: What to avoid in the output.
            width / height: Output resolution (512 or 1024 for SDXL).
            num_inference_steps: Denoising steps (20–50 is typical).
            guidance_scale: How strongly to follow the prompt (7–12 range).
            seed: Set for reproducible outputs.

        Returns:
            PIL Image
        """
        if self.pipeline is None:
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        with torch.no_grad():
            autocast_ctx = (
                torch.cuda.amp.autocast() if self.device == "cuda" else torch.no_grad()
            )
            with autocast_ctx:
                result = self.pipeline(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                )

        return result.images[0]

    def unload(self):
        """Free GPU memory."""
        if self.pipeline:
            self.pipeline.to("cpu")
            del self.pipeline
            self.pipeline = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            import gc
            gc.collect()
            logger.info("Pipeline unloaded")

    def get_info(self) -> Dict[str, Any]:
        return self.model_info.copy()

    # ── Internals ────────────────────────────────────────────────────────

    def _pick_device(self, force_cpu: bool):
        if force_cpu:
            return "cpu", torch.float32
        if torch.cuda.is_available():
            logger.info(f"CUDA: {torch.cuda.get_device_name(0)}")
            return "cuda", torch.float16
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            logger.info("Apple Silicon MPS")
            return "mps", torch.float32
        logger.warning("No GPU found — using CPU")
        return "cpu", torch.float32

    def _apply_optimizations(self):
        try:
            self.pipeline.enable_attention_slicing()
        except Exception:
            pass
        if self.device == "cuda":
            try:
                self.pipeline.enable_xformers_memory_efficient_attention()
                logger.info("xFormers enabled")
            except Exception:
                pass
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass
