"""
Unified Trainer for FloorMind.
Handles SD 1.5, SD 2.1, and SDXL 1.0 with a single training loop.
"""

import logging
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from peft import PeftModel

from floormind.model import freeze_non_lora

logger = logging.getLogger(__name__)


class Trainer:
    """
    Single unified trainer for all supported SD variants.
    Instantiate with a config dict (parsed from a YAML config file).
    """

    def __init__(self, cfg: Dict, components: Dict, dataloader: DataLoader):
        self.cfg = cfg
        self.components = components
        self.dataloader = dataloader
        self.model_type = cfg["model"]["type"]
        self.output_dir = Path(cfg["checkpoint"]["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = self._setup_device()
        self._move_to_device()
        freeze_non_lora(components, self.model_type)
        self._setup_optimizer()
        self._setup_scheduler()

        self.global_step = 0
        self.best_loss = float("inf")
        self.history: Dict[str, List] = {"step": [], "loss": [], "lr": [], "epoch": []}

        # Save config snapshot for reproducibility
        with open(self.output_dir / "config.json", "w") as f:
            json.dump(cfg, f, indent=2, default=str)
        logger.info(f"Config snapshot saved to {self.output_dir / 'config.json'}")

    # ── Setup ──────────────────────────────────────────────────────────────

    def _setup_device(self) -> torch.device:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"CUDA: {torch.cuda.get_device_name(0)} | "
                        f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Apple Silicon MPS")
        else:
            device = torch.device("cpu")
            logger.warning("CPU mode — training will be very slow")
        return device

    def _move_to_device(self):
        for key in ["vae", "unet", "text_encoder"]:
            self.components[key].to(self.device)
        if self.model_type == "sdxl":
            self.components["text_encoder_2"].to(self.device)

    def _setup_optimizer(self):
        train_cfg = self.cfg["training"]
        trainable_params = [p for p in self.components["unet"].parameters() if p.requires_grad]

        if train_cfg.get("use_8bit_adam", False):
            try:
                import bitsandbytes as bnb
                self.optimizer = bnb.optim.AdamW8bit(
                    trainable_params, lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"]
                )
                logger.info("Using 8-bit AdamW")
                return
            except ImportError:
                logger.warning("bitsandbytes not available, falling back to AdamW")

        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
            betas=(0.9, 0.999),
            eps=1e-8,
        )

    def _setup_scheduler(self):
        train_cfg = self.cfg["training"]
        total_steps = len(self.dataloader) * train_cfg["num_epochs"]
        scheduler_type = train_cfg.get("lr_scheduler", "cosine")

        if scheduler_type == "cosine":
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=total_steps, eta_min=train_cfg["learning_rate"] * 0.01
            )
        elif scheduler_type == "one_cycle":
            self.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=train_cfg["learning_rate"],
                total_steps=total_steps,
                pct_start=train_cfg.get("warmup_ratio", 0.05),
                anneal_strategy="cos",
            )
        else:
            self.lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps
            )

    # ── Text Encoding ───────────────────────────────────────────────────────

    def encode_text(self, prompts: List[str]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode text prompts. Returns (hidden_states, pooled_embeds_or_None)."""
        tokenizer = self.components["tokenizer"]
        text_encoder = self.components["text_encoder"]

        inputs = tokenizer(
            prompts, padding="max_length", max_length=tokenizer.model_max_length,
            truncation=True, return_tensors="pt"
        )

        with torch.no_grad():
            outputs = text_encoder(inputs.input_ids.to(self.device))

        if self.model_type == "sdxl":
            tokenizer_2 = self.components["tokenizer_2"]
            text_encoder_2 = self.components["text_encoder_2"]
            inputs_2 = tokenizer_2(
                prompts, padding="max_length", max_length=tokenizer_2.model_max_length,
                truncation=True, return_tensors="pt"
            )
            with torch.no_grad():
                outputs_2 = text_encoder_2(inputs_2.input_ids.to(self.device), output_hidden_states=True)

            hidden_states_1 = outputs.last_hidden_state
            hidden_states_2 = outputs_2.hidden_states[-2]
            hidden_states = torch.cat([hidden_states_1, hidden_states_2], dim=-1)
            pooled = outputs_2.text_embeds
            return hidden_states, pooled

        return outputs.last_hidden_state, None

    # ── Training Step ───────────────────────────────────────────────────────

    def training_step(self, batch: Dict) -> torch.Tensor:
        images = batch["image"].to(self.device)
        prompts = batch["text"]
        bsz = images.shape[0]

        # Encode image → latent
        with torch.no_grad():
            latents = self.components["vae"].encode(images).latent_dist.sample()
            latents = latents * self.components["vae"].config.scaling_factor

        # Sample noise & timestep
        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0, self.components["noise_scheduler"].config.num_train_timesteps,
            (bsz,), device=self.device
        ).long()
        noisy_latents = self.components["noise_scheduler"].add_noise(latents, noise, timesteps)

        # Encode text
        hidden_states, pooled = self.encode_text(prompts)

        # UNet forward
        if self.model_type == "sdxl":
            resolution = self.cfg["data"]["resolution"]
            add_time_ids = torch.tensor(
                [[resolution, resolution, 0, 0, resolution, resolution]] * bsz,
                device=self.device, dtype=pooled.dtype
            )
            noise_pred = self.components["unet"](
                noisy_latents, timesteps,
                encoder_hidden_states=hidden_states,
                added_cond_kwargs={"text_embeds": pooled, "time_ids": add_time_ids},
            ).sample
        else:
            noise_pred = self.components["unet"](
                noisy_latents, timesteps, encoder_hidden_states=hidden_states
            ).sample

        return F.mse_loss(noise_pred, noise, reduction="mean")

    # ── Main Train Loop ─────────────────────────────────────────────────────

    def train(self) -> int:
        train_cfg = self.cfg["training"]
        ckpt_cfg = self.cfg["checkpoint"]
        logger.info(f"Starting training | epochs={train_cfg['num_epochs']} | "
                    f"batch={train_cfg['batch_size']} | lr={train_cfg['learning_rate']}")

        start = datetime.now()

        for epoch in range(train_cfg["num_epochs"]):
            self.components["unet"].train()
            epoch_losses = []

            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{train_cfg['num_epochs']}")

            for batch in pbar:
                loss = self.training_step(batch)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.components["unet"].parameters(), train_cfg["max_grad_norm"]
                )

                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

                epoch_losses.append(loss.item())
                current_lr = self.lr_scheduler.get_last_lr()[0]
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{current_lr:.2e}")

                if self.global_step % ckpt_cfg["logging_steps"] == 0:
                    self.history["step"].append(self.global_step)
                    self.history["loss"].append(loss.item())
                    self.history["lr"].append(current_lr)
                    self.history["epoch"].append(epoch)

                if self.global_step % ckpt_cfg["save_steps"] == 0 and self.global_step > 0:
                    self._save_checkpoint(epoch, self.global_step)

                self.global_step += 1

            avg_loss = float(np.mean(epoch_losses))
            logger.info(f"Epoch {epoch+1} | avg_loss={avg_loss:.4f}")

            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self._save_checkpoint(epoch, self.global_step, is_best=True)

            if (epoch + 1) % ckpt_cfg["validation_epochs"] == 0:
                self._generate_validation_images(epoch + 1)

        elapsed = datetime.now() - start
        logger.info(f"Training complete | time={elapsed} | best_loss={self.best_loss:.4f}")
        self._save_final_model()
        self._save_history()
        return self.global_step

    # ── Checkpointing ───────────────────────────────────────────────────────

    def _save_checkpoint(self, epoch: int, step: int, is_best: bool = False):
        name = "best_model" if is_best else f"checkpoint-epoch{epoch}-step{step}"
        ckpt_dir = self.output_dir / name
        ckpt_dir.mkdir(exist_ok=True)

        if isinstance(self.components["unet"], PeftModel):
            self.components["unet"].save_pretrained(ckpt_dir / "unet_lora")

        torch.save({
            "epoch": epoch,
            "step": step,
            "best_loss": self.best_loss,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.lr_scheduler.state_dict(),
        }, ckpt_dir / "training_state.pt")

        logger.info(f"Saved checkpoint: {name}")

    def _save_final_model(self):
        final_dir = self.output_dir / "final_model"
        final_dir.mkdir(exist_ok=True)

        # Merge LoRA into base weights
        merged_unet = self.components["unet"].merge_and_unload()

        if self.model_type == "sdxl":
            pipeline = StableDiffusionXLPipeline(
                vae=self.components["vae"],
                text_encoder=self.components["text_encoder"],
                text_encoder_2=self.components["text_encoder_2"],
                tokenizer=self.components["tokenizer"],
                tokenizer_2=self.components["tokenizer_2"],
                unet=merged_unet,
                scheduler=DPMSolverMultistepScheduler.from_config(
                    self.components["noise_scheduler"].config
                ),
            )
        else:
            pipeline = StableDiffusionPipeline(
                vae=self.components["vae"],
                text_encoder=self.components["text_encoder"],
                tokenizer=self.components["tokenizer"],
                unet=merged_unet,
                scheduler=DPMSolverMultistepScheduler.from_config(
                    self.components["noise_scheduler"].config
                ),
                safety_checker=None,
                feature_extractor=None,
            )

        pipeline.save_pretrained(final_dir)
        logger.info(f"Final merged model saved to: {final_dir}")

    def _save_history(self):
        import pandas as pd
        if not self.history["step"]:
            return
        df = pd.DataFrame(self.history)
        df.to_csv(self.output_dir / "training_history.csv", index=False)

        try:
            import matplotlib.pyplot as plt
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            ax1.plot(df["step"], df["loss"], alpha=0.8)
            ax1.set(xlabel="Step", ylabel="Loss", title="Training Loss")
            ax1.grid(alpha=0.3)
            ax2.plot(df["step"], df["lr"], color="orange", alpha=0.8)
            ax2.set(xlabel="Step", ylabel="LR", title="Learning Rate")
            ax2.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.output_dir / "training_curves.png", dpi=200)
            plt.close()
        except Exception:
            pass

    def _generate_validation_images(self, epoch: int):
        self.components["unet"].eval()
        val_dir = self.output_dir / "validation"
        val_dir.mkdir(exist_ok=True)

        if self.model_type == "sdxl":
            pipeline = StableDiffusionXLPipeline(
                vae=self.components["vae"],
                text_encoder=self.components["text_encoder"],
                text_encoder_2=self.components["text_encoder_2"],
                tokenizer=self.components["tokenizer"],
                tokenizer_2=self.components["tokenizer_2"],
                unet=self.components["unet"],
                scheduler=DPMSolverMultistepScheduler.from_config(
                    self.components["noise_scheduler"].config
                ),
            )
        else:
            pipeline = StableDiffusionPipeline(
                vae=self.components["vae"],
                text_encoder=self.components["text_encoder"],
                tokenizer=self.components["tokenizer"],
                unet=self.components["unet"],
                scheduler=DPMSolverMultistepScheduler.from_config(
                    self.components["noise_scheduler"].config
                ),
                safety_checker=None,
                feature_extractor=None,
            )

        pipeline = pipeline.to(self.device)
        pipeline.set_progress_bar_config(disable=True)

        prompts = self.cfg["inference"]["validation_prompts"]
        for i, prompt in enumerate(prompts):
            with torch.no_grad():
                image = pipeline(
                    prompt,
                    num_inference_steps=self.cfg["inference"]["num_inference_steps"],
                    guidance_scale=self.cfg["inference"]["guidance_scale"],
                    height=self.cfg["data"]["resolution"],
                    width=self.cfg["data"]["resolution"],
                ).images[0]
            image.save(val_dir / f"epoch{epoch:03d}_sample{i+1}.png")

        logger.info(f"Validation images saved to {val_dir}")
        self.components["unet"].train()
