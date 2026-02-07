"""DreamBooth diffusion training loop with PEFT adapter support."""

import itertools
import logging
import math
import os
from typing import Any, Dict

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers.optimization import get_scheduler
from tqdm.auto import tqdm

from src.data.dataset import DreamBoothDataset, collate_fn
from src.models.adapters import apply_adapter
from src.models.pipeline import load_pipeline_components
from src.training.prior import generate_prior_preservation_images

logger = logging.getLogger(__name__)


class DreamBoothTrainer:
    """Orchestrates DreamBooth training with PEFT adapters on Stable Diffusion.

    Handles the full training pipeline: loading components, applying adapters,
    generating prior preservation images, preparing data, running the training
    loop, and saving adapter weights.

    Args:
        config: Training configuration dictionary.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def train(self) -> str:
        """Execute the full DreamBooth training pipeline.

        Returns:
            Path to the output directory with saved adapter weights.
        """
        config = self.config

        # Set up accelerator
        accelerator = Accelerator(
            gradient_accumulation_steps=config.get("gradient_accumulation_steps", 1),
            mixed_precision=config.get("mixed_precision", "no"),
            log_with="tensorboard",
            project_dir=os.path.join(
                config.get("output_dir", "output"),
                config.get("logging_dir", "logs"),
            ),
        )

        if config.get("seed") is not None:
            set_seed(config["seed"])

        # Step 1: Generate prior preservation images
        generate_prior_preservation_images(config, accelerator)

        # Step 2: Load pipeline components
        tokenizer, text_encoder, vae, unet, noise_scheduler = (
            load_pipeline_components(config)
        )

        # Step 3: Apply PEFT adapters
        unet = apply_adapter(unet, config, component="unet")

        train_text_encoder = config.get("train_text_encoder", False)
        if not train_text_encoder:
            text_encoder.requires_grad_(False)
        else:
            text_encoder = apply_adapter(
                text_encoder, config, component="text_encoder"
            )

        if config.get("gradient_checkpointing", False):
            unet.enable_gradient_checkpointing()

        # Step 4: Prepare dataset and dataloader
        with_prior = config.get("with_prior_preservation", False)
        train_dataset = DreamBoothDataset(
            instance_data_root=config["instance_data_dir"],
            instance_prompt=config["instance_prompt"],
            class_data_root=config.get("class_data_dir") if with_prior else None,
            class_prompt=config.get("class_prompt"),
            tokenizer=tokenizer,
            size=config.get("resolution", 512),
            center_crop=config.get("center_crop", False),
        )

        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=config.get("train_batch_size", 1),
            shuffle=True,
            collate_fn=lambda examples: collate_fn(examples, with_prior),
            num_workers=1,
        )

        # Optimizer
        use_8bit_adam = config.get("use_8bit_adam", False)
        if use_8bit_adam:
            import bitsandbytes as bnb
            optimizer_class = bnb.optim.AdamW8bit
        else:
            optimizer_class = torch.optim.AdamW

        params_to_optimize = (
            itertools.chain(unet.parameters(), text_encoder.parameters())
            if train_text_encoder
            else unet.parameters()
        )
        optimizer = optimizer_class(
            params_to_optimize,
            lr=config.get("learning_rate", 5e-4),
            betas=(0.9, 0.999),
            weight_decay=1e-2,
            eps=1e-8,
        )

        # LR scheduler
        max_train_steps = config.get("max_train_steps")
        num_epochs = config.get("num_train_epochs", 1)
        grad_accum = config.get("gradient_accumulation_steps", 1)
        num_update_steps_per_epoch = math.ceil(len(train_dataloader) / grad_accum)

        if max_train_steps is None:
            max_train_steps = num_epochs * num_update_steps_per_epoch

        lr_scheduler = get_scheduler(
            config.get("lr_scheduler", "constant"),
            optimizer=optimizer,
            num_warmup_steps=config.get("lr_warmup_steps", 0) * grad_accum,
            num_training_steps=max_train_steps * grad_accum,
        )

        # Prepare with accelerator
        if train_text_encoder:
            unet, text_encoder, optimizer, train_dataloader, lr_scheduler = (
                accelerator.prepare(
                    unet, text_encoder, optimizer, train_dataloader, lr_scheduler
                )
            )
        else:
            unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
                unet, optimizer, train_dataloader, lr_scheduler
            )

        # Move frozen components to device with appropriate dtype
        weight_dtype = torch.float32
        if accelerator.mixed_precision == "fp16":
            weight_dtype = torch.float16
        elif accelerator.mixed_precision == "bf16":
            weight_dtype = torch.bfloat16

        vae.to(accelerator.device, dtype=weight_dtype)
        if not train_text_encoder:
            text_encoder.to(accelerator.device, dtype=weight_dtype)

        # Recalculate steps
        num_update_steps_per_epoch = math.ceil(len(train_dataloader) / grad_accum)
        num_epochs = math.ceil(max_train_steps / num_update_steps_per_epoch)

        if accelerator.is_main_process:
            accelerator.init_trackers("dreambooth")

        # Step 5: Training loop
        total_batch_size = (
            config.get("train_batch_size", 1)
            * accelerator.num_processes
            * grad_accum
        )
        logger.info("***** Running DreamBooth training *****")
        logger.info(f"  Num examples = {len(train_dataset)}")
        logger.info(f"  Num epochs = {num_epochs}")
        logger.info(f"  Batch size per device = {config.get('train_batch_size', 1)}")
        logger.info(f"  Total train batch size = {total_batch_size}")
        logger.info(f"  Gradient accumulation steps = {grad_accum}")
        logger.info(f"  Total optimization steps = {max_train_steps}")

        global_step = 0
        progress_bar = tqdm(
            range(max_train_steps),
            disable=not accelerator.is_local_main_process,
            desc="Training",
        )

        prior_loss_weight = config.get("prior_loss_weight", 1.0)
        max_grad_norm = config.get("max_grad_norm", 1.0)

        for epoch in range(num_epochs):
            unet.train()
            if train_text_encoder:
                text_encoder.train()

            for step, batch in enumerate(train_dataloader):
                with accelerator.accumulate(unet):
                    # Encode images to latent space
                    latents = vae.encode(
                        batch["pixel_values"].to(dtype=weight_dtype)
                    ).latent_dist.sample()
                    latents = latents * 0.18215

                    # Sample noise and timesteps
                    noise = torch.randn_like(latents)
                    bsz = latents.shape[0]
                    timesteps = torch.randint(
                        0,
                        noise_scheduler.config.num_train_timesteps,
                        (bsz,),
                        device=latents.device,
                    ).long()

                    # Forward diffusion
                    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                    # Text conditioning
                    encoder_hidden_states = text_encoder(batch["input_ids"])[0]

                    # UNet prediction
                    model_pred = unet(
                        noisy_latents, timesteps, encoder_hidden_states
                    ).sample

                    # Determine target based on prediction type
                    if noise_scheduler.config.prediction_type == "epsilon":
                        target = noise
                    elif noise_scheduler.config.prediction_type == "v_prediction":
                        target = noise_scheduler.get_velocity(latents, noise, timesteps)
                    else:
                        raise ValueError(
                            f"Unknown prediction type: "
                            f"{noise_scheduler.config.prediction_type}"
                        )

                    # Compute loss with optional prior preservation
                    if with_prior:
                        model_pred, model_pred_prior = torch.chunk(
                            model_pred, 2, dim=0
                        )
                        target, target_prior = torch.chunk(target, 2, dim=0)

                        loss = F.mse_loss(
                            model_pred.float(), target.float(), reduction="mean"
                        )
                        prior_loss = F.mse_loss(
                            model_pred_prior.float(),
                            target_prior.float(),
                            reduction="mean",
                        )
                        loss = loss + prior_loss_weight * prior_loss
                    else:
                        loss = F.mse_loss(
                            model_pred.float(), target.float(), reduction="mean"
                        )

                    accelerator.backward(loss)

                    if accelerator.sync_gradients:
                        params_to_clip = (
                            itertools.chain(
                                unet.parameters(), text_encoder.parameters()
                            )
                            if train_text_encoder
                            else unet.parameters()
                        )
                        accelerator.clip_grad_norm_(params_to_clip, max_grad_norm)

                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1

                logs = {
                    "loss": loss.detach().item(),
                    "lr": lr_scheduler.get_last_lr()[0],
                }
                progress_bar.set_postfix(**logs)
                accelerator.log(logs, step=global_step)

                if global_step >= max_train_steps:
                    break

        # Step 6: Save adapter weights
        accelerator.wait_for_everyone()
        output_dir = config.get("output_dir", "output")

        if accelerator.is_main_process:
            os.makedirs(output_dir, exist_ok=True)

            unwrapped_unet = accelerator.unwrap_model(unet)
            unwrapped_unet.save_pretrained(
                os.path.join(output_dir, "unet"),
                state_dict=accelerator.get_state_dict(unet),
            )
            logger.info(f"Saved UNet adapter to {output_dir}/unet")

            if train_text_encoder:
                unwrapped_text_encoder = accelerator.unwrap_model(text_encoder)
                unwrapped_text_encoder.save_pretrained(
                    os.path.join(output_dir, "text_encoder"),
                    state_dict=accelerator.get_state_dict(text_encoder),
                )
                logger.info(
                    f"Saved text encoder adapter to {output_dir}/text_encoder"
                )

        accelerator.end_training()
        logger.info("Training complete!")

        return output_dir
