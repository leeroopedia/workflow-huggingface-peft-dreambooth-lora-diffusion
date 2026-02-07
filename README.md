# DreamBooth LoRA Diffusion

> Personalize Stable Diffusion to generate images of any specific subject using parameter-efficient DreamBooth training with LoRA, LoHa, or LoKr adapters.

## Overview

### What is this?

This workflow teaches a Stable Diffusion model to recognize and recreate a specific subject — a pet, a person, a product, an art style — from just 3–10 reference images. It uses DreamBooth, a personalization technique that binds a unique text token (e.g., "sks") to your subject, combined with parameter-efficient fine-tuning (PEFT) adapters so that only a small fraction of the model's weights are updated.

### Why use this?

Full DreamBooth fine-tuning requires significant GPU memory (often 24 GB+) and produces multi-gigabyte model copies. By applying PEFT adapters (LoRA, LoHa, or LoKr) to the UNet and optionally the text encoder, this workflow:

- **Reduces GPU memory** to ~10–16 GB, making training feasible on consumer GPUs.
- **Produces tiny adapter files** (a few MB) instead of full model copies.
- **Enables adapter swapping** — load different subject adapters on the same base model without reloading 4+ GB each time.
- **Supports prior preservation** to prevent the model from forgetting how to generate generic images of the broader class.

### When to use this?

Use this workflow when you have a small set of images of a subject and want to generate novel images of that subject in new contexts.

**Example use cases:**
- Personalized avatar generation from a few selfies
- Product visualization in different settings from catalog photos
- Pet portraits in various artistic styles from phone photos
- Artistic style transfer from a handful of reference artworks

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with 10+ GB VRAM (16+ GB recommended)
- CUDA 11.8+ with PyTorch 2.0+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-peft-dreambooth-lora-diffusion.git
cd workflow-huggingface-peft-dreambooth-lora-diffusion
pip install -r requirements.txt
```

### Basic Usage

1. **Prepare your images** — place 3–10 images of your subject in a directory:

```bash
mkdir -p data/instance_images
# Copy your subject images into data/instance_images/
```

2. **Train the adapter:**

```bash
python scripts/train.py \
    --config config/default.yaml \
    --instance_data_dir data/instance_images \
    --instance_prompt "a photo of sks dog" \
    --max_train_steps 400
```

3. **Generate images with the trained adapter:**

```bash
python scripts/generate.py \
    --model_path CompVis/stable-diffusion-v1-4 \
    --adapter_path output/unet \
    --prompt "a photo of sks dog on the beach at sunset" \
    --num_images 4
```

---

## Project Structure

```
workflow-huggingface-peft-dreambooth-lora-diffusion/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default training hyperparameters
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # DreamBoothDataset, collate_fn
│   ├── models/
│   │   ├── __init__.py
│   │   ├── pipeline.py           # Load SD components (VAE, UNet, etc.)
│   │   └── adapters.py           # PEFT adapter config and application
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py            # DreamBoothTrainer orchestration
│   │   └── prior.py              # Prior preservation image generation
│   └── utils/
│       ├── __init__.py
│       └── config.py             # YAML config loading, CLI parsing
└── scripts/
    ├── train.py                  # Training entry point
    └── generate.py               # Inference with trained adapter
```

**Why this structure?** This is an ML training workflow, so the repository follows a standard ML project layout: `config/` for hyperparameters, `src/` for library code organized by responsibility (data, models, training, utils), and `scripts/` for user-facing entry points. This separation keeps the training logic modular — you can swap adapter types, change the dataset, or modify the training loop independently.

---

## Configuration

All training parameters are controlled via `config/default.yaml`. CLI arguments override YAML values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `pretrained_model_name_or_path` | Base Stable Diffusion model | `CompVis/stable-diffusion-v1-4` |
| `instance_prompt` | Prompt with unique identifier | `a photo of sks dog` |
| `adapter_type` | PEFT adapter type | `lora` |
| `adapter_r` | Adapter rank | `8` |
| `adapter_alpha` | Adapter scaling factor | `32` |
| `with_prior_preservation` | Enable prior preservation loss | `true` |
| `prior_loss_weight` | Weight for prior preservation term | `1.0` |
| `num_class_images` | Number of class images to generate | `100` |
| `max_train_steps` | Total optimization steps | `400` |
| `learning_rate` | Optimizer learning rate | `5e-4` |
| `train_batch_size` | Per-device batch size | `1` |
| `mixed_precision` | Mixed precision mode | `fp16` |
| `resolution` | Training image resolution | `512` |
| `train_text_encoder` | Also adapt the text encoder | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow executes six steps:

1. **Load Pipeline Components** — Loads the tokenizer, CLIP text encoder, VAE, UNet, and DDPM noise scheduler from a pretrained Stable Diffusion checkpoint.

2. **Apply PEFT Adapters** — Injects LoRA (or LoHa/LoKr) layers into the UNet's cross-attention modules. Optionally adapts the text encoder as well.

3. **Generate Prior Preservation Images** — If enabled, generates class images (e.g., generic dog photos) using the pretrained model to serve as regularization during training.

4. **Prepare Training Data** — Loads instance images and optional class images, applies image transforms (resize, crop, normalize), and builds batched dataloaders.

5. **Run Diffusion Training Loop** — For each step: encode images to latents via VAE, add noise, predict noise with the UNet, compute MSE loss (with optional prior preservation term), and update adapter weights.

6. **Save Adapter Weights** — Saves the trained adapter as `adapter_config.json` + `adapter_model.safetensors` (typically a few MB).

### Adapter Types

| Adapter | Description | When to use |
|---------|-------------|-------------|
| `lora` | Low-Rank Adaptation — decomposes weight updates into two low-rank matrices | General-purpose, well-tested default |
| `loha` | Low-Rank Hadamard — uses Hadamard product of two low-rank matrices | Alternative decomposition, can capture different patterns |
| `lokr` | Low-Rank Kronecker — uses Kronecker product decomposition | Good for convolution-heavy modules |

### Training with Prior Preservation

Prior preservation prevents the model from "forgetting" the general class while learning the specific subject. Enable it with:

```bash
python scripts/train.py \
    --config config/default.yaml \
    --with_prior_preservation \
    --class_prompt "a photo of a dog" \
    --class_data_dir data/class_images \
    --num_class_images 100
```

### Training the Text Encoder

For stronger personalization, you can also adapt the text encoder:

```bash
python scripts/train.py \
    --config config/default.yaml \
    --train_text_encoder
```

### Multi-GPU Training

Use HuggingFace Accelerate for distributed training:

```bash
accelerate config  # one-time setup
accelerate launch scripts/train.py --config config/default.yaml
```

---

## References

- [PEFT Library (HuggingFace)](https://github.com/huggingface/peft) — Parameter-Efficient Fine-Tuning
- [DreamBooth Paper](https://arxiv.org/abs/2208.12242) — Ruiz et al., "DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation"
- [LoRA Paper](https://arxiv.org/abs/2106.09685) — Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models"
- [Diffusers Library (HuggingFace)](https://github.com/huggingface/diffusers) — Stable Diffusion implementation
- [PEFT DreamBooth Examples](https://github.com/huggingface/peft/tree/main/examples/lora_dreambooth) — Source training scripts

---

## License

Apache 2.0
