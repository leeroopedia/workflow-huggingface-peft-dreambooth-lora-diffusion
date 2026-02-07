#!/usr/bin/env python3
"""
DreamBooth LoRA Diffusion Training Script

Personalize a Stable Diffusion model to generate images of a specific subject
using DreamBooth with PEFT adapters (LoRA, LoHa, or LoKr).

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --instance_data_dir ./my_images --instance_prompt "a photo of sks dog"
    python scripts/train.py --help

With Accelerate (multi-GPU):
    accelerate launch scripts/train.py --config config/default.yaml
"""

import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.trainer import DreamBoothTrainer
from src.utils.config import build_argument_parser, load_config, merge_config_and_args

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    # Load YAML config and merge with CLI overrides
    config = load_config(args.config)
    config = merge_config_and_args(config, args)

    logger.info("Starting DreamBooth LoRA Diffusion training")
    logger.info(f"  Model: {config.get('pretrained_model_name_or_path')}")
    logger.info(f"  Adapter: {config.get('adapter_type', 'lora')}")
    logger.info(f"  Instance prompt: {config.get('instance_prompt')}")
    logger.info(f"  Output: {config.get('output_dir', 'output')}")

    trainer = DreamBoothTrainer(config)
    output_dir = trainer.train()

    logger.info(f"Adapter weights saved to {output_dir}")


if __name__ == "__main__":
    main()
