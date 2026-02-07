"""Generate prior preservation images using the pretrained Stable Diffusion pipeline."""

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict

import torch
from diffusers import DiffusionPipeline
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)


def generate_prior_preservation_images(
    config: Dict[str, Any],
    accelerator: Any,
) -> None:
    """Generate class images for prior preservation loss.

    Uses the pretrained Stable Diffusion pipeline to generate generic class
    images (e.g., "a photo of a dog") that serve as a regularization dataset.
    Only generates images if the existing count in ``class_data_dir`` is below
    ``num_class_images``.

    Args:
        config: Training configuration dict.
        accelerator: HuggingFace Accelerate instance for device placement.
    """
    if not config.get("with_prior_preservation", False):
        logger.info("Prior preservation disabled, skipping class image generation")
        return

    class_data_dir = Path(config["class_data_dir"])
    class_data_dir.mkdir(parents=True, exist_ok=True)
    cur_class_images = len(list(class_data_dir.iterdir()))
    num_class_images = config.get("num_class_images", 100)

    if cur_class_images >= num_class_images:
        logger.info(
            f"Found {cur_class_images} existing class images "
            f"(target: {num_class_images}), skipping generation"
        )
        return

    num_new_images = num_class_images - cur_class_images
    logger.info(f"Generating {num_new_images} class images for prior preservation")

    # Determine dtype
    dtype = torch.float16 if accelerator.device.type == "cuda" else torch.float32
    prior_precision = config.get("prior_generation_precision")
    if prior_precision == "fp32":
        dtype = torch.float32
    elif prior_precision == "fp16":
        dtype = torch.float16
    elif prior_precision == "bf16":
        dtype = torch.bfloat16

    pipeline = DiffusionPipeline.from_pretrained(
        config["pretrained_model_name_or_path"],
        torch_dtype=dtype,
        safety_checker=None,
        revision=config.get("revision"),
    )
    pipeline.set_progress_bar_config(disable=True)
    pipeline.to(accelerator.device)

    sample_batch_size = config.get("sample_batch_size", 4)
    class_prompt = config["class_prompt"]

    for i in tqdm(
        range(0, num_new_images, sample_batch_size),
        desc="Generating class images",
        disable=not accelerator.is_local_main_process,
    ):
        batch_size = min(sample_batch_size, num_new_images - i)
        images = pipeline([class_prompt] * batch_size).images

        for j, image in enumerate(images):
            hash_val = hashlib.sha1(image.tobytes()).hexdigest()
            filename = class_data_dir / f"{cur_class_images + i + j}-{hash_val}.jpg"
            image.save(filename)

    del pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info(f"Generated {num_new_images} class images in {class_data_dir}")
