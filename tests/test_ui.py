"""
Tests for avatar UI module.
"""

import json
import random
import sys
from unittest.mock import patch, MagicMock
from contextlib import contextmanager
from PIL import Image
import pytest


# Mock torch and diffusers before importing avatar.ui
class MockTorch:
    float16 = "float16"
    float32 = "float32"
    dtype = type  # For type annotation torch.dtype
    autocast_entered = False
    inference_mode_entered = False
    autocast_ever_entered = False
    inference_mode_ever_entered = False
    cuda_available = True

    class Generator:
        """Deterministic torch.Generator stand-in: same seed, same draws."""

        def __init__(self, device):
            self.device = device
            self._seed = None
            self._rng = random.Random()  # noqa: S311 - test PRNG, not crypto

        def manual_seed(self, seed):
            self._seed = seed
            # Test PRNG, not crypto.
            self._rng = random.Random(seed)  # noqa: S311
            return self

        def draw(self):
            return self._rng.random()

    class Cuda:
        @staticmethod
        def is_available():
            return MockTorch.cuda_available

        @staticmethod
        def empty_cache():
            pass

    cuda = Cuda()

    @staticmethod
    @contextmanager
    def autocast(device):
        MockTorch.autocast_entered = True
        MockTorch.autocast_ever_entered = True
        try:
            yield
        finally:
            MockTorch.autocast_entered = False

    @staticmethod
    @contextmanager
    def inference_mode():
        MockTorch.inference_mode_entered = True
        MockTorch.inference_mode_ever_entered = True
        try:
            yield
        finally:
            MockTorch.inference_mode_entered = False


# Create mock modules
mock_diffusers = MagicMock()
mock_stable_diffusion_pipeline_class = MagicMock()
mock_ddim_scheduler = MagicMock()

# Set the class on the diffusers module so that
# "from diffusers import StableDiffusionPipeline" works
mock_diffusers.StableDiffusionPipeline = mock_stable_diffusion_pipeline_class
mock_diffusers.DDIMScheduler = mock_ddim_scheduler

# Safety checker components loaded explicitly for single-file (.ckpt)
# checkpoints
mock_safety_checker_module = MagicMock()
mock_safety_checker_class = (
    mock_safety_checker_module.StableDiffusionSafetyChecker
)
mock_transformers = MagicMock()
mock_clip_image_processor = mock_transformers.CLIPImageProcessor

# Create MOCK INSTANCE of MockTorch (not the class itself)
mock_torch_instance = MockTorch()

sys.modules['torch'] = mock_torch_instance
sys.modules['diffusers'] = mock_diffusers
sys.modules['diffusers.pipelines'] = mock_diffusers.pipelines
sys.modules['diffusers.pipelines.stable_diffusion'] = (
    mock_diffusers.pipelines.stable_diffusion
)
sys.modules['diffusers.pipelines.stable_diffusion.safety_checker'] = (
    mock_safety_checker_module
)
sys.modules['transformers'] = mock_transformers

# Now import after mocking
from avatar.ui import AvatarGenerator  # noqa: E402

torch = mock_torch_instance
mock_stable_diffusion_pipeline = mock_stable_diffusion_pipeline_class


class MockStableDiffusionPipeline:
    """Mock pipeline for testing without loading actual model."""

    def __init__(self):
        self.scheduler = MagicMock()
        self.device = "cpu"
        self.safety_checker = None
        self.feature_extractor = None
        self.calls = []

    def to(self, device):
        self.device = device
        return self

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        mock_output = MagicMock()
        mock_output.images = [
            Image.new(
                'RGB',
                (kwargs.get('width', 512), kwargs.get('height', 512)),
                color='red',
            )
            for _ in range(kwargs.get('num_images_per_prompt', 1))
        ]
        return mock_output


class MockSingleFilePipeline:
    """Mock pipeline for single file checkpoint testing."""

    def __init__(self):
        self.scheduler = MagicMock()
        self.device = "cpu"
        self.safety_checker = None
        self.feature_extractor = None

    def to(self, device):
        self.device = device
        return self

    def __call__(self, **kwargs):
        mock_output = MagicMock()
        mock_output.images = [
            Image.new(
                'RGB',
                (kwargs.get('width', 512), kwargs.get('height', 512)),
                color='blue',
            )
            for _ in range(kwargs.get('num_images_per_prompt', 1))
        ]
        return mock_output


def _make_fake_loader(loads_checker_by_default):
    """Loader double that mimics diffusers.

    from_pretrained loads the safety checker components unless a kwarg
    overrides them. With diffusers 0.30, from_single_file leaves them as
    None unless they are passed explicitly.
    """

    def _fake_loader(*args, **kwargs):
        pipe = MockStableDiffusionPipeline()
        default_checker = (
            MagicMock(name="loaded_safety_checker")
            if loads_checker_by_default
            else None
        )
        default_extractor = (
            MagicMock(name="loaded_feature_extractor")
            if loads_checker_by_default
            else None
        )
        pipe.safety_checker = kwargs.get("safety_checker", default_checker)
        pipe.feature_extractor = kwargs.get(
            "feature_extractor", default_extractor
        )
        return pipe

    return _fake_loader


def test_avatar_generator_generate_returns_pil_image():
    """AvatarGenerator("/model/path", device="cpu").generate("test") gives PIL Image 512x512"""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    gen = AvatarGenerator("/model/path", device="cpu")
    img = gen.generate("test")

    assert isinstance(img, Image.Image)
    assert img.size == (512, 512)


def test_avatar_generator_load_returns_self_with_pipeline():
    """AvatarGenerator("/model/path", device="cpu").load() gives self with pipeline loaded"""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    gen = AvatarGenerator("/model/path", device="cpu")
    result = gen.load()

    assert result is gen
    assert gen._pipe is not None
    assert isinstance(gen._pipe, MockStableDiffusionPipeline)


def test_avatar_generator_context_manager_loads_and_unloads():
    """AvatarGenerator("/model/path", device="cpu") in context manager gives generator that unloads on exit"""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    with AvatarGenerator("/model/path", device="cpu") as gen:
        assert gen._pipe is not None

    assert gen._pipe is None


def test_avatar_generator_ckpt_safety_checker_true_loads_components():
    """AvatarGenerator("/model/path.ckpt", device="cpu", safety_checker=True).load() gives pipeline with safety_checker and feature_extractor loaded"""
    is_ckpt = True
    loader_name = "from_single_file"
    loader = getattr(mock_stable_diffusion_pipeline, loader_name)
    loader.reset_mock()
    mock_safety_checker_class.from_pretrained.reset_mock()
    mock_clip_image_processor.from_pretrained.reset_mock()
    loader.side_effect = _make_fake_loader(loads_checker_by_default=not is_ckpt)
    try:
        gen = AvatarGenerator("/model/path.ckpt", device="cpu", safety_checker=True)
        gen.load()
    finally:
        loader.side_effect = None

    # Verify safety checker components were loaded
    mock_safety_checker_class.from_pretrained.assert_called_once_with(
        "CompVis/stable-diffusion-safety-checker",
        torch_dtype=torch.float32,
    )
    mock_clip_image_processor.from_pretrained.assert_called_once_with(
        "CompVis/stable-diffusion-safety-checker"
    )
    assert gen._pipe.safety_checker is not None
    assert gen._pipe.feature_extractor is not None


def test_avatar_generator_cuda_loads_float16():
    """AvatarGenerator("/model/path", device="cuda").load() gives pipeline with torch_dtype=float16"""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    gen = AvatarGenerator("/model/path", device="cuda")
    gen.load()

    call_args = mock_stable_diffusion_pipeline.from_pretrained.call_args
    assert call_args[1]['torch_dtype'] == torch.float16


def test_avatar_generator_multiple_generate_calls_single_load():
    """gen = AvatarGenerator("/model/path", device="cpu"); gen.generate("p1"); gen.generate("p2") gives 2 calls to pipeline, 1 load"""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    # Reset call count before test
    mock_stable_diffusion_pipeline.from_pretrained.reset_mock()

    gen = AvatarGenerator("/model/path", device="cpu")
    gen.generate("p1")
    gen.generate("p2")

    # Pipeline should have been called twice
    assert len(mock_pipe_instance.calls) == 2
    # from_pretrained should only be called once
    assert mock_stable_diffusion_pipeline.from_pretrained.call_count == 1


def test_avatar_generator_generate_with_seed():
    """AvatarGenerator("/model/path", device="cpu").generate("prompt", seed=42) gives call with generator._seed=42"""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    gen = AvatarGenerator("/model/path", device="cpu")
    gen.generate("prompt", seed=42)

    call_kwargs = mock_pipe_instance.calls[0]
    assert call_kwargs['generator'] is not None
    assert call_kwargs['generator']._seed == 42


def test_avatar_generator_unload_sets_pipe_none():
    """AvatarGenerator("/model/path", device="cpu").unload() gives _pipe=None"""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    gen = AvatarGenerator("/model/path", device="cpu")
    gen.load()
    assert gen._pipe is not None

    gen.unload()
    assert gen._pipe is None
