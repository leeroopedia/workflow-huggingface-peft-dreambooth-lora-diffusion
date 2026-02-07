"""Configuration loading from YAML files with CLI override support."""

import argparse
import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary with configuration parameters.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded config from {config_path}")
    return config


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with all DreamBooth training options.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="DreamBooth LoRA Diffusion Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML config file (default: config/default.yaml)",
    )

    # Model
    parser.add_argument("--pretrained_model_name_or_path", type=str)
    parser.add_argument("--revision", type=str, default=None)

    # Data
    parser.add_argument("--instance_data_dir", type=str)
    parser.add_argument("--instance_prompt", type=str)
    parser.add_argument("--class_data_dir", type=str, default=None)
    parser.add_argument("--class_prompt", type=str, default=None)
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--center_crop", action="store_true", default=None)

    # Adapter
    parser.add_argument("--adapter_type", type=str, choices=["lora", "loha", "lokr"])
    parser.add_argument("--adapter_r", type=int)
    parser.add_argument("--adapter_alpha", type=int)
    parser.add_argument("--adapter_dropout", type=float)
    parser.add_argument("--train_text_encoder", action="store_true", default=None)

    # Prior preservation
    parser.add_argument("--with_prior_preservation", action="store_true", default=None)
    parser.add_argument("--prior_loss_weight", type=float)
    parser.add_argument("--num_class_images", type=int)

    # Training
    parser.add_argument("--train_batch_size", type=int)
    parser.add_argument("--max_train_steps", type=int)
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--lr_scheduler", type=str)
    parser.add_argument("--lr_warmup_steps", type=int)
    parser.add_argument("--gradient_accumulation_steps", type=int)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=None)
    parser.add_argument("--mixed_precision", type=str, choices=["no", "fp16", "bf16"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max_grad_norm", type=float)
    parser.add_argument("--use_8bit_adam", action="store_true", default=None)

    # Output
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--logging_dir", type=str)
    parser.add_argument("--checkpointing_steps", type=int)

    # Validation
    parser.add_argument("--validation_prompt", type=str, default=None)
    parser.add_argument("--num_validation_images", type=int)
    parser.add_argument("--validation_steps", type=int)

    return parser


def merge_config_and_args(
    config: Dict[str, Any], args: argparse.Namespace
) -> Dict[str, Any]:
    """Merge YAML config with CLI arguments. CLI args take precedence.

    Args:
        config: Dictionary loaded from YAML.
        args: Parsed CLI arguments.

    Returns:
        Merged configuration dictionary.
    """
    args_dict = {k: v for k, v in vars(args).items() if v is not None and k != "config"}
    config.update(args_dict)
    return config
