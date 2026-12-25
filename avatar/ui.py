"""
UI-friendly wrapper for DreamBooth-trained Stable Diffusion models.
Provides AvatarGenerator class with managed pipeline lifecycle for web UIs.
"""

from typing import Any, Optional

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

from avatar.inference import generate_image, load_pipeline


class AvatarGenerator:
    """
    Managed wrapper around a DreamBooth pipeline for single-image generation.

    Loads the pipeline once and reuses it across multiple generation calls.
    Designed for Gradio/Streamlit web UIs where the model stays loaded.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: Optional[torch.dtype] = None,
        safety_checker: Optional[bool] = None,
        scheduler: Optional[Any] = None,
    ):
        """
        Initialize generator configuration.

        Args:
            model_path: Path to trained model directory (diffusers format) or .ckpt file.
            device: Device to load pipeline on ("cuda" or "cpu").
            dtype: Torch dtype for model weights (float16 on CUDA, float32 on CPU by default).
            safety_checker: If True, enable safety checker; False/None disable for speed.
            scheduler: Optional diffusers scheduler instance to override default.
        """
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.safety_checker = safety_checker
        self.scheduler = scheduler
        self._pipe: Optional[StableDiffusionPipeline] = None

    def load(self) -> "AvatarGenerator":
        """Load the pipeline if not already loaded. Returns self for chaining."""
        if self._pipe is None:
            self._pipe = load_pipeline(
                model_path=self.model_path,
                device=self.device,
                dtype=self.dtype,
                safety_checker=self.safety_checker,
                scheduler=self.scheduler,
            )
        return self

    def unload(self) -> None:
        """Release the pipeline and free GPU memory."""
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        guidance_scale: float = 7.5,
        num_inference_steps: int = 50,
        height: int = 512,
        width: int = 512,
        seed: Optional[int] = None,
    ) -> Image.Image:
        """
        Generate a single image.

        Args:
            prompt: Text prompt for generation.
            negative_prompt: Negative prompt to avoid unwanted features.
            guidance_scale: Classifier-free guidance scale.
            num_inference_steps: Number of denoising steps.
            height: Output image height in pixels.
            width: Output image width in pixels.
            seed: Random seed for reproducibility (None = random).

        Returns:
            Single generated PIL Image.
        """
        if self._pipe is None:
            self.load()

        images = generate_image(
            pipe=self._pipe,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_samples=1,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            height=height,
            width=width,
            seed=seed,
        )
        return images[0]

    def __enter__(self) -> "AvatarGenerator":
        """Context manager entry: loads pipeline."""
        return self.load()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit: unloads pipeline."""
        self.unload()
