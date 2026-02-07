"""Load individual Stable Diffusion pipeline components."""

import logging
from typing import Any, Dict, Optional, Tuple

import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from transformers import AutoTokenizer, PretrainedConfig

logger = logging.getLogger(__name__)


def _import_text_encoder_class(
    pretrained_model_name_or_path: str, revision: Optional[str]
) -> type:
    """Resolve the text encoder class from model config.

    Args:
        pretrained_model_name_or_path: HuggingFace model identifier or path.
        revision: Model revision.

    Returns:
        The text encoder class (e.g., CLIPTextModel).
    """
    text_encoder_config = PretrainedConfig.from_pretrained(
        pretrained_model_name_or_path,
        subfolder="text_encoder",
        revision=revision,
    )
    model_class = text_encoder_config.architectures[0]

    if model_class == "CLIPTextModel":
        from transformers import CLIPTextModel
        return CLIPTextModel
    elif model_class == "RobertaSeriesModelWithTransformation":
        from diffusers.pipelines.alt_diffusion.modeling_roberta_series import (
            RobertaSeriesModelWithTransformation,
        )
        return RobertaSeriesModelWithTransformation
    else:
        raise ValueError(f"Unsupported text encoder class: {model_class}")


def load_pipeline_components(
    config: Dict[str, Any],
) -> Tuple[Any, Any, AutoencoderKL, UNet2DConditionModel, DDPMScheduler]:
    """Load all Stable Diffusion pipeline components.

    Loads the tokenizer, text encoder, VAE, UNet, and noise scheduler from
    a pretrained Stable Diffusion model. The VAE is frozen since it is only
    used for encoding/decoding during training.

    Args:
        config: Configuration dict with at least ``pretrained_model_name_or_path``.

    Returns:
        Tuple of (tokenizer, text_encoder, vae, unet, noise_scheduler).
    """
    model_path = config["pretrained_model_name_or_path"]
    revision = config.get("revision")

    logger.info(f"Loading pipeline components from {model_path}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, subfolder="tokenizer", revision=revision, use_fast=False,
    )

    # Text encoder
    text_encoder_cls = _import_text_encoder_class(model_path, revision)
    text_encoder = text_encoder_cls.from_pretrained(
        model_path, subfolder="text_encoder", revision=revision,
    )

    # VAE (frozen throughout training)
    vae = AutoencoderKL.from_pretrained(
        model_path, subfolder="vae", revision=revision,
    )
    vae.requires_grad_(False)

    # UNet (trainable via adapter)
    unet = UNet2DConditionModel.from_pretrained(
        model_path, subfolder="unet", revision=revision,
    )

    # Noise scheduler
    noise_scheduler = DDPMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
    )

    logger.info("Pipeline components loaded successfully")
    return tokenizer, text_encoder, vae, unet, noise_scheduler
