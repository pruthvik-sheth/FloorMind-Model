"""
Model definitions and LoRA setup for FloorMind.
Supports SD 1.5, SD 2.1, and SDXL 1.0.
"""

import logging
from typing import Dict, Tuple, Optional

import torch
from diffusers import (
    UNet2DConditionModel,
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
)
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

logger = logging.getLogger(__name__)


def load_sd_components(model_name: str, model_type: str = "sd", dtype: torch.dtype = torch.float32) -> Dict:
    """
    Load all components for a Stable Diffusion model.

    Args:
        model_name: HuggingFace model ID or local path.
        model_type: "sd" for SD 1.5 / 2.1, "sdxl" for SDXL 1.0.
        dtype: torch dtype for model weights.

    Returns:
        dict with keys: tokenizer, text_encoder, vae, unet, noise_scheduler
                        (+ tokenizer_2, text_encoder_2 for SDXL)
    """
    logger.info(f"Loading {model_type.upper()} components from: {model_name}")

    components = {}

    if model_type == "sdxl":
        components["tokenizer"] = CLIPTokenizer.from_pretrained(model_name, subfolder="tokenizer")
        components["tokenizer_2"] = CLIPTokenizer.from_pretrained(model_name, subfolder="tokenizer_2")
        components["text_encoder"] = CLIPTextModel.from_pretrained(
            model_name, subfolder="text_encoder", torch_dtype=dtype
        )
        components["text_encoder_2"] = CLIPTextModelWithProjection.from_pretrained(
            model_name, subfolder="text_encoder_2", torch_dtype=dtype
        )
    else:
        components["tokenizer"] = CLIPTokenizer.from_pretrained(model_name, subfolder="tokenizer")
        components["text_encoder"] = CLIPTextModel.from_pretrained(
            model_name, subfolder="text_encoder", torch_dtype=dtype
        )

    components["vae"] = AutoencoderKL.from_pretrained(model_name, subfolder="vae", torch_dtype=dtype)
    components["unet"] = UNet2DConditionModel.from_pretrained(model_name, subfolder="unet", torch_dtype=dtype)
    components["noise_scheduler"] = DDPMScheduler.from_pretrained(model_name, subfolder="scheduler")

    logger.info(f"UNet params: {sum(p.numel() for p in components['unet'].parameters()) / 1e6:.1f}M")
    return components


def build_lora_unet(unet: UNet2DConditionModel, lora_cfg: Dict) -> UNet2DConditionModel:
    """
    Wrap a UNet with LoRA adapters using PEFT.

    Args:
        unet: Base UNet model.
        lora_cfg: Dict with keys: rank, alpha, dropout, target_modules.

    Returns:
        UNet wrapped with LoRA (only adapter weights require grad).
    """
    config = LoraConfig(
        r=lora_cfg["rank"],
        lora_alpha=lora_cfg["alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["dropout"],
        bias="none",
    )
    unet = get_peft_model(unet, config)

    trainable = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    total = sum(p.numel() for p in unet.parameters())
    logger.info(f"LoRA trainable params: {trainable / 1e6:.2f}M ({100 * trainable / total:.2f}% of UNet)")

    return unet


def freeze_non_lora(components: Dict, model_type: str = "sd"):
    """Freeze VAE and text encoders — only LoRA-wrapped UNet trains."""
    components["vae"].requires_grad_(False)
    components["text_encoder"].requires_grad_(False)
    if model_type == "sdxl":
        components["text_encoder_2"].requires_grad_(False)
    logger.info("Frozen: VAE, text encoder(s)")


def get_dtype(mixed_precision: str, device: torch.device) -> torch.dtype:
    """Resolve the appropriate torch dtype based on mixed_precision config."""
    if mixed_precision == "bf16" and torch.cuda.is_available():
        if torch.cuda.get_device_capability()[0] >= 8:
            return torch.bfloat16
    if mixed_precision == "fp16":
        return torch.float16
    return torch.float32


def load_pipeline_for_inference(
    model_path: str,
    lora_path: Optional[str] = None,
    model_type: str = "sdxl",
    dtype: torch.dtype = torch.float16,
):
    """
    Load a full pipeline for inference, optionally attaching a saved LoRA adapter.

    Args:
        model_path: Path to base model or fine-tuned full pipeline.
        lora_path: Optional path to saved LoRA adapter weights.
        model_type: "sd" or "sdxl".
        dtype: Inference dtype.
    """
    PipelineClass = StableDiffusionXLPipeline if model_type == "sdxl" else StableDiffusionPipeline

    pipeline = PipelineClass.from_pretrained(model_path, torch_dtype=dtype, use_safetensors=True)

    if lora_path:
        logger.info(f"Attaching LoRA from: {lora_path}")
        pipeline.unet = PeftModel.from_pretrained(pipeline.unet, lora_path)
        pipeline.unet.eval()

    return pipeline
