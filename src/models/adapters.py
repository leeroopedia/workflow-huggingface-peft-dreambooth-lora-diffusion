"""PEFT adapter configuration and application for UNet and text encoder."""

import logging
from typing import Any, Dict, List, Union

import torch.nn as nn
from peft import LoraConfig, get_peft_model

logger = logging.getLogger(__name__)

# Default target modules for each component
DEFAULT_UNET_TARGET_MODULES = ["to_q", "to_v", "query", "value"]
DEFAULT_TEXT_ENCODER_TARGET_MODULES = ["q_proj", "v_proj"]

# Extended target modules for comprehensive adaptation
EXTENDED_UNET_TARGET_MODULES = [
    "to_q", "to_k", "to_v", "proj", "proj_in", "proj_out",
    "conv", "conv1", "conv2", "conv_shortcut",
    "to_out.0", "time_emb_proj", "ff.net.2",
]
EXTENDED_TEXT_ENCODER_TARGET_MODULES = [
    "fc1", "fc2", "q_proj", "k_proj", "v_proj", "out_proj",
]


def create_adapter_config(
    adapter_type: str,
    r: int = 8,
    alpha: int = 32,
    dropout: float = 0.0,
    bias: str = "none",
    target_modules: Union[List[str], None] = None,
) -> Union[LoraConfig, Any]:
    """Create a PEFT adapter configuration.

    Supports LoRA, LoHa, and LoKr adapter types. LoHa and LoKr require
    the ``peft`` library to have these config classes available.

    Args:
        adapter_type: Type of adapter - "lora", "loha", or "lokr".
        r: Rank of the adapter decomposition.
        alpha: Scaling factor (effective scaling = alpha / r).
        dropout: Dropout probability for adapter layers.
        bias: Bias training mode - "none", "all", or "lora_only".
        target_modules: List of module names to apply the adapter to.

    Returns:
        Configured PEFT adapter config instance.

    Raises:
        ValueError: If adapter_type is not recognized.
    """
    if adapter_type == "lora":
        config = LoraConfig(
            r=r,
            lora_alpha=alpha,
            target_modules=target_modules or DEFAULT_UNET_TARGET_MODULES,
            lora_dropout=dropout,
            bias=bias,
        )
    elif adapter_type == "loha":
        from peft import LoHaConfig
        config = LoHaConfig(
            r=r,
            alpha=alpha,
            target_modules=target_modules or EXTENDED_UNET_TARGET_MODULES,
            rank_dropout=dropout,
            module_dropout=0.0,
            init_weights=True,
        )
    elif adapter_type == "lokr":
        from peft import LoKrConfig
        config = LoKrConfig(
            r=r,
            alpha=alpha,
            target_modules=target_modules or EXTENDED_UNET_TARGET_MODULES,
            rank_dropout=dropout,
            module_dropout=0.0,
            init_weights=True,
        )
    else:
        raise ValueError(
            f"Unknown adapter type: {adapter_type}. Choose from: lora, loha, lokr"
        )

    return config


def apply_adapter(
    model: nn.Module,
    config: Dict[str, Any],
    component: str = "unet",
) -> nn.Module:
    """Apply a PEFT adapter to a model component.

    Args:
        model: The model to wrap with the adapter (UNet or text encoder).
        config: Full training configuration dict.
        component: Which component is being adapted - "unet" or "text_encoder".

    Returns:
        The PEFT-wrapped model with adapter layers injected.
    """
    adapter_type = config.get("adapter_type", "lora")
    r = config.get("adapter_r", 8)
    alpha = config.get("adapter_alpha", 32)
    dropout = config.get("adapter_dropout", 0.0)
    bias = config.get("adapter_bias", "none")

    if component == "text_encoder":
        r = config.get("text_encoder_r", r)
        alpha = config.get("text_encoder_alpha", alpha)
        dropout = config.get("text_encoder_dropout", dropout)
        target_modules = config.get(
            "text_encoder_target_modules", DEFAULT_TEXT_ENCODER_TARGET_MODULES
        )
    else:
        target_modules = config.get("unet_target_modules", DEFAULT_UNET_TARGET_MODULES)

    adapter_config = create_adapter_config(
        adapter_type=adapter_type,
        r=r,
        alpha=alpha,
        dropout=dropout,
        bias=bias,
        target_modules=target_modules,
    )

    peft_model = get_peft_model(model, adapter_config)

    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    pct = 100 * trainable_params / total_params if total_params > 0 else 0

    logger.info(
        f"[{component}] Applied {adapter_type} adapter: "
        f"trainable={trainable_params:,} / total={total_params:,} ({pct:.2f}%)"
    )

    return peft_model
