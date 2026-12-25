"""
Inference utilities for DreamBooth-trained Stable Diffusion models.
Provides pipeline loading and image generation functions for web UI
integration.
"""

import json
import os

import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
from PIL import Image
from contextlib import nullcontext
from typing import Any, List, Optional


SAFETY_CHECKER_REPO = "CompVis/stable-diffusion-safety-checker"


def _load_safety_checker_components(dtype: torch.dtype) -> dict:
    """Load the SD safety checker and CLIP image processor.

    Used for single-file (.ckpt) checkpoints.
    """
    from diffusers.pipelines.stable_diffusion.safety_checker import (
        StableDiffusionSafetyChecker,
    )
    from transformers import CLIPImageProcessor

    return {
        "safety_checker": StableDiffusionSafetyChecker.from_pretrained(
            SAFETY_CHECKER_REPO, torch_dtype=dtype
        ),
        "feature_extractor": CLIPImageProcessor.from_pretrained(
            SAFETY_CHECKER_REPO
        ),
    }


def _folder_null_components(model_path: str) -> set:
    """Safety components a local diffusers folder records as null.

    Reads model_index.json; returns an empty set when it is not a local
    folder (e.g. a Hub repo id) or the file cannot be read.
    """
    index = os.path.join(model_path, "model_index.json")
    try:
        with open(index, encoding="utf-8") as fh:
            config = json.load(fh)
    except (OSError, ValueError):
        return set()
    return {
        name
        for name in ("safety_checker", "feature_extractor")
        if not isinstance(config.get(name), list)
        or any(part is None for part in config[name])
    }


def load_pipeline(
    model_path: str,
    device: str = "cuda",
    dtype: Optional[torch.dtype] = None,
    safety_checker: Optional[bool] = None,
    scheduler: Optional[Any] = None,
) -> StableDiffusionPipeline:
    """
    Load a DreamBooth-trained Stable Diffusion pipeline.

    Args:
        model_path: Path to trained model directory (diffusers format) or
            .ckpt file.
        device: Device to load pipeline on ("cuda" or "cpu").
        dtype: Torch dtype for model weights (float16 on CUDA, float32 on
            CPU by default).
        safety_checker: Screening is OFF by default. If True, keep the
            safety checker (for .ckpt files it is loaded explicitly from
            CompVis/stable-diffusion-safety-checker); if False or None (the
            default), disable it for speed. Pass True to screen outputs.
        scheduler: Optional diffusers scheduler instance to use instead of
            the default. When None, diffusers folders get a DDIMScheduler and
            .ckpt files use the scheduler selected by from_single_file. When
            given, it explicitly overrides the scheduler for both formats.

    Returns:
        Loaded StableDiffusionPipeline ready for inference.
    """
    if dtype is None:
        dtype = (
            torch.float16
            if str(device).split(":")[0] == "cuda"
            else torch.float32
        )

    is_ckpt = model_path.endswith(".ckpt")

    pipe_kwargs = {
        "torch_dtype": dtype,
    }

    if safety_checker is False or safety_checker is None:
        pipe_kwargs["safety_checker"] = None
        pipe_kwargs["feature_extractor"] = None

    # An explicit scheduler always wins. Otherwise diffusers folders default
    # to DDIMScheduler, while .ckpt files use the scheduler selected by
    # from_single_file.
    # The DDIM default is built from the folder's own scheduler config so
    # settings such as prediction_type (e.g. v_prediction) are kept.
    if scheduler is None and not is_ckpt:
        scheduler = DDIMScheduler.from_pretrained(
            model_path, subfolder="scheduler"
        )
    if scheduler is not None:
        pipe_kwargs["scheduler"] = scheduler

    if is_ckpt:
        if safety_checker is True:
            # from_single_file does not load the safety checker on its own
            # (it is left as None), so load it explicitly the same way
            # diffusers' legacy load_safety_checker path did.
            pipe_kwargs.update(_load_safety_checker_components(dtype))
        # Single-file checkpoint — use from_single_file
        pipe = StableDiffusionPipeline.from_single_file(
            model_path,
            **pipe_kwargs,
        )
    else:
        # Diffusers folder format. Diffusers rejects a folder that keeps its
        # checker but records a null feature_extractor, so when screening is
        # requested pass a feature extractor in before construction.
        if (
            safety_checker is True
            and "feature_extractor" in _folder_null_components(model_path)
        ):
            from transformers import CLIPImageProcessor

            extractor = CLIPImageProcessor.from_pretrained(SAFETY_CHECKER_REPO)
            pipe_kwargs["feature_extractor"] = extractor
        pipe = StableDiffusionPipeline.from_pretrained(
            model_path,
            **pipe_kwargs,
        )
        # A folder can record null safety components (e.g. one saved after
        # loading with screening off). When screening was requested, fill in
        # whatever is missing and keep components that are already present.
        if safety_checker is True and (
            getattr(pipe, "safety_checker", None) is None
            or getattr(pipe, "feature_extractor", None) is None
        ):
            components = _load_safety_checker_components(dtype)
            for name, component in components.items():
                if getattr(pipe, name, None) is None:
                    setattr(pipe, name, component)

    pipe = pipe.to(device)
    return pipe


def generate_image(
    pipe: StableDiffusionPipeline,
    prompt: str,
    negative_prompt: str = "",
    num_samples: int = 1,
    guidance_scale: float = 7.5,
    num_inference_steps: int = 50,
    height: int = 512,
    width: int = 512,
    seed: Optional[int] = None,
) -> List[Image.Image]:
    """
    Generate images using a loaded DreamBooth pipeline.

    Args:
        pipe: Pre-loaded StableDiffusionPipeline from load_pipeline().
        prompt: Text prompt for generation.
        negative_prompt: Negative prompt to avoid unwanted features.
        num_samples: Number of images to generate per prompt.
        guidance_scale: Classifier-free guidance scale.
        num_inference_steps: Number of denoising steps.
        height: Output image height in pixels.
        width: Output image width in pixels.
        seed: Random seed for reproducibility (None = random).

    Returns:
        List of generated PIL Images.
    """
    generator = None
    if seed is not None:
        generator = torch.Generator(device=pipe.device).manual_seed(seed)

    device_type = getattr(pipe.device, "type", str(pipe.device)).split(":")[0]
    autocast_context = (
        torch.autocast(device_type) if device_type == "cuda" else nullcontext()
    )
    with autocast_context, torch.inference_mode():
        output = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_images_per_prompt=num_samples,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
            generator=generator,
        )

    return output.images
