#!/usr/bin/env python3
"""
Generate images using a trained DreamBooth LoRA adapter.

Loads a base Stable Diffusion model and applies the trained PEFT adapter
to generate personalized images.

Usage:
    python scripts/generate.py \\
        --model_path CompVis/stable-diffusion-v1-4 \\
        --adapter_path output/unet \\
        --prompt "a photo of sks dog on the beach" \\
        --output_dir generated_images \\
        --num_images 4
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler
from peft import PeftModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="Pretrained Stable Diffusion model name or path.",
    )
    parser.add_argument(
        "--adapter_path", type=str, required=True,
        help="Path to the saved PEFT adapter directory (e.g., output/unet).",
    )
    parser.add_argument(
        "--text_encoder_adapter_path", type=str, default=None,
        help="Optional path to a trained text encoder adapter.",
    )
    parser.add_argument(
        "--prompt", type=str, required=True,
        help="Text prompt for image generation.",
    )
    parser.add_argument(
        "--negative_prompt", type=str, default=None,
        help="Negative prompt to steer generation away from.",
    )
    parser.add_argument(
        "--output_dir", type=str, default="generated_images",
        help="Directory to save generated images.",
    )
    parser.add_argument(
        "--num_images", type=int, default=4,
        help="Number of images to generate.",
    )
    parser.add_argument(
        "--num_inference_steps", type=int, default=30,
        help="Number of denoising steps.",
    )
    parser.add_argument(
        "--guidance_scale", type=float, default=7.5,
        help="Classifier-free guidance scale.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--resolution", type=int, default=512,
        help="Output image resolution.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    logger.info(f"Loading base pipeline from {args.model_path}")
    pipeline = DiffusionPipeline.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        safety_checker=None,
    )

    # Apply LoRA adapter to UNet
    logger.info(f"Loading UNet adapter from {args.adapter_path}")
    pipeline.unet = PeftModel.from_pretrained(pipeline.unet, args.adapter_path)

    # Optionally apply text encoder adapter
    if args.text_encoder_adapter_path:
        logger.info(
            f"Loading text encoder adapter from {args.text_encoder_adapter_path}"
        )
        pipeline.text_encoder = PeftModel.from_pretrained(
            pipeline.text_encoder, args.text_encoder_adapter_path
        )

    # Use DPM-Solver++ for faster inference
    pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
        pipeline.scheduler.config
    )
    pipeline = pipeline.to(device)

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device=device).manual_seed(args.seed)

    logger.info(f"Generating {args.num_images} images with prompt: '{args.prompt}'")

    for i in range(args.num_images):
        image = pipeline(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            height=args.resolution,
            width=args.resolution,
            generator=generator,
        ).images[0]

        image_path = output_dir / f"image_{i:04d}.png"
        image.save(image_path)
        logger.info(f"Saved {image_path}")

    logger.info(f"All images saved to {output_dir}")


if __name__ == "__main__":
    main()
