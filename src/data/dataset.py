"""DreamBooth dataset for loading instance and class images with prompts."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)


class DreamBoothDataset(Dataset):
    """Dataset for DreamBooth training with instance and optional class images.

    Loads subject-specific instance images and optionally class images for
    prior preservation. Applies standard image transforms (resize, crop,
    normalize) and tokenizes the associated text prompts.

    Args:
        instance_data_root: Directory containing the instance (subject) images.
        instance_prompt: Text prompt describing the instance (e.g., "a photo of sks dog").
        tokenizer: HuggingFace tokenizer for encoding prompts.
        class_data_root: Optional directory with class images for prior preservation.
        class_prompt: Optional text prompt for the class (e.g., "a photo of a dog").
        size: Target image resolution (square). Default: 512.
        center_crop: Whether to center-crop instead of random-crop. Default: False.
    """

    def __init__(
        self,
        instance_data_root: str,
        instance_prompt: str,
        tokenizer: Any,
        class_data_root: Optional[str] = None,
        class_prompt: Optional[str] = None,
        size: int = 512,
        center_crop: bool = False,
    ):
        self.size = size
        self.center_crop = center_crop
        self.tokenizer = tokenizer

        self.instance_data_root = Path(instance_data_root)
        if not self.instance_data_root.exists():
            raise ValueError(
                f"Instance images directory does not exist: {instance_data_root}"
            )

        self.instance_images_path = sorted(
            [p for p in self.instance_data_root.iterdir() if p.is_file()]
        )
        self.num_instance_images = len(self.instance_images_path)
        if self.num_instance_images == 0:
            raise ValueError(
                f"No images found in instance directory: {instance_data_root}"
            )
        self.instance_prompt = instance_prompt
        self._length = self.num_instance_images

        if class_data_root is not None:
            self.class_data_root = Path(class_data_root)
            self.class_data_root.mkdir(parents=True, exist_ok=True)
            self.class_images_path = sorted(
                [p for p in self.class_data_root.iterdir() if p.is_file()]
            )
            self.num_class_images = len(self.class_images_path)
            self._length = max(self.num_class_images, self.num_instance_images)
            self.class_prompt = class_prompt
        else:
            self.class_data_root = None

        self.image_transforms = transforms.Compose([
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

        logger.info(
            f"Loaded {self.num_instance_images} instance images from {instance_data_root}"
        )
        if self.class_data_root is not None:
            logger.info(
                f"Loaded {self.num_class_images} class images from {class_data_root}"
            )

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> Dict[str, Any]:
        example: Dict[str, Any] = {}
        instance_image = Image.open(
            self.instance_images_path[index % self.num_instance_images]
        )
        if instance_image.mode != "RGB":
            instance_image = instance_image.convert("RGB")
        example["instance_images"] = self.image_transforms(instance_image)
        example["instance_prompt_ids"] = self.tokenizer(
            self.instance_prompt,
            truncation=True,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids

        if self.class_data_root:
            class_image = Image.open(
                self.class_images_path[index % self.num_class_images]
            )
            if class_image.mode != "RGB":
                class_image = class_image.convert("RGB")
            example["class_images"] = self.image_transforms(class_image)
            example["class_prompt_ids"] = self.tokenizer(
                self.class_prompt,
                truncation=True,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                return_tensors="pt",
            ).input_ids

        return example


class PromptDataset(Dataset):
    """Simple dataset to generate prompts for class image generation.

    Args:
        prompt: The text prompt to repeat.
        num_samples: Number of samples to generate.
    """

    def __init__(self, prompt: str, num_samples: int):
        self.prompt = prompt
        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return {"prompt": self.prompt, "index": index}


def collate_fn(
    examples: List[Dict[str, Any]], with_prior_preservation: bool = False
) -> Dict[str, torch.Tensor]:
    """Collate function for DreamBooth DataLoader.

    Combines instance (and optionally class) images and prompt IDs into
    batched tensors. When prior preservation is enabled, class examples are
    concatenated after instance examples in the same batch.

    Args:
        examples: List of sample dicts from DreamBoothDataset.
        with_prior_preservation: Whether to include class images in the batch.

    Returns:
        Batch dict with "input_ids" and "pixel_values" tensors.
    """
    input_ids = [example["instance_prompt_ids"] for example in examples]
    pixel_values = [example["instance_images"] for example in examples]

    if with_prior_preservation:
        input_ids += [example["class_prompt_ids"] for example in examples]
        pixel_values += [example["class_images"] for example in examples]

    pixel_values = torch.stack(pixel_values)
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
    input_ids = torch.cat(input_ids, dim=0)

    return {"input_ids": input_ids, "pixel_values": pixel_values}
