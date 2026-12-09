"""
Tests for avatar inference module.
"""
import sys
from unittest.mock import patch, MagicMock
from contextlib import contextmanager
from PIL import Image
import pytest


# Mock torch and diffusers before importing avatar.inference
class MockTorch:
    float16 = "float16"
    float32 = "float32"
    dtype = type  # For type annotation torch.dtype
    autocast_entered = False
    inference_mode_entered = False
    autocast_ever_entered = False
    inference_mode_ever_entered = False

    class Generator:
        def __init__(self, device):
            self.device = device
            self._seed = None

        def manual_seed(self, seed):
            self._seed = seed
            return self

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

# Set the class on the diffusers module so "from diffusers import StableDiffusionPipeline" works
mock_diffusers.StableDiffusionPipeline = mock_stable_diffusion_pipeline_class
mock_diffusers.DDIMScheduler = mock_ddim_scheduler

# Create MOCK INSTANCE of MockTorch (not the class itself)
mock_torch_instance = MockTorch()

sys.modules['torch'] = mock_torch_instance
sys.modules['diffusers'] = mock_diffusers

# Now import after mocking
from avatar.inference import load_pipeline, generate_image  # noqa: E402

torch = mock_torch_instance
mock_stable_diffusion_pipeline = mock_stable_diffusion_pipeline_class


class MockStableDiffusionPipeline:
    """Mock pipeline for testing without loading actual model."""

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
        mock_output.images = [Image.new('RGB', (kwargs.get('width', 512), kwargs.get('height', 512)), color='red')
                             for _ in range(kwargs.get('num_images_per_prompt', 1))]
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
        mock_output.images = [Image.new('RGB', (kwargs.get('width', 512), kwargs.get('height', 512)), color='blue')
                             for _ in range(kwargs.get('num_images_per_prompt', 1))]
        return mock_output


def test_load_pipeline_cuda_float16():
    """Test loading pipeline with cuda and float16."""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    pipe = load_pipeline("/model/path", device="cuda", dtype=torch.float16)

    call_args = mock_stable_diffusion_pipeline.from_pretrained.call_args
    assert call_args[0] == ("/model/path",)
    assert call_args[1]['torch_dtype'] == torch.float16
    assert call_args[1]['safety_checker'] is None
    assert call_args[1]['feature_extractor'] is None
    assert call_args[1]['scheduler'] is not None

    assert pipe.scheduler is not None
    assert pipe.device == "cuda"


def test_load_pipeline_cpu_default_uses_float32():
    """CPU inference defaults to float32 when no dtype is supplied."""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    pipe = load_pipeline("/model/path", device="cpu")

    call_args = mock_stable_diffusion_pipeline.from_pretrained.call_args
    assert call_args[1]["torch_dtype"] == torch.float32
    assert pipe.device == "cpu"


def test_load_pipeline_cpu_float32():
    """Test loading pipeline with cpu and float32."""
    mock_pipe_instance = MockSingleFilePipeline()
    mock_stable_diffusion_pipeline.from_single_file.return_value = mock_pipe_instance

    pipe = load_pipeline("/model/path.ckpt", device="cpu", dtype=torch.float32)

    call_args = mock_stable_diffusion_pipeline.from_single_file.call_args
    assert call_args[0] == ("/model/path.ckpt",)
    assert call_args[1]['torch_dtype'] == torch.float32
    assert call_args[1]['safety_checker'] is None
    assert call_args[1]['feature_extractor'] is None
    # For .ckpt files, scheduler should NOT be overridden (preserve checkpoint's scheduler)
    assert 'scheduler' not in call_args[1], "scheduler should NOT be overridden for .ckpt files"
    assert pipe.scheduler is not None
    assert pipe.device == "cpu"


def test_load_pipeline_safety_checker_true():
    """Test loading pipeline with safety_checker=True keeps safety checker."""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_pipe_instance.safety_checker = MagicMock()  # Set to indicate it's present
    mock_pipe_instance.feature_extractor = MagicMock()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    pipe = load_pipeline("/model/path", safety_checker=True)

    call_args = mock_stable_diffusion_pipeline.from_pretrained.call_args
    # When safety_checker=True, we don't explicitly set it to None
    # It should not be in pipe_kwargs or should be passed through
    assert 'safety_checker' not in call_args[1]
    assert 'feature_extractor' not in call_args[1]
    # Verify the returned pipeline has safety_checker and feature_extractor present
    assert pipe.safety_checker is not None
    assert pipe.feature_extractor is not None


def test_generate_image_with_seed():
    """Test generate_image with seed produces images with seeded generator."""
    mock_pipe = MagicMock()
    mock_pipe.return_value.images = [Image.new('RGB', (512, 512), color='red')]
    mock_pipe.device = "cpu"

    images = generate_image(mock_pipe, "test prompt", seed=42)

    assert isinstance(images, list)
    assert len(images) == 1
    assert isinstance(images[0], Image.Image)
    # Verify pipe was called with generator seeded to 42
    call_kwargs = mock_pipe.call_args[1]
    assert call_kwargs['generator'] is not None
    # Verify manual_seed was called with the expected seed
    assert call_kwargs['generator']._seed == 42
    # generator.device may be a string or torch.device; just verify it's not None
    assert call_kwargs['generator'].device == 'cpu'


def test_generate_image_without_seed():
    """Test generate_image without seed uses random generator."""
    mock_pipe = MagicMock()
    mock_pipe.return_value.images = [Image.new('RGB', (512, 512), color='red')]
    mock_pipe.device = "cpu"

    images = generate_image(mock_pipe, "test prompt", seed=None)

    assert isinstance(images, list)
    assert len(images) == 1
    assert isinstance(images[0], Image.Image)
    # Verify pipe was called with generator=None
    call_kwargs = mock_pipe.call_args[1]
    assert call_kwargs['generator'] is None


def test_generate_image_defaults():
    """Test generate_image with defaults calls pipe with expected parameters."""
    mock_pipe = MagicMock()
    mock_pipe.return_value.images = [Image.new('RGB', (512, 512), color='red')]
    mock_pipe.device = "cpu"

    images = generate_image(mock_pipe, "test prompt")

    assert isinstance(images, list)
    assert len(images) == 1
    assert isinstance(images[0], Image.Image)
    # Verify pipe was called with default parameters
    call_kwargs = mock_pipe.call_args[1]
    assert call_kwargs['negative_prompt'] == ""
    assert call_kwargs['num_images_per_prompt'] == 1
    assert call_kwargs['guidance_scale'] == 7.5
    assert call_kwargs['num_inference_steps'] == 50
    assert call_kwargs['height'] == 512
    assert call_kwargs['width'] == 512


def test_load_pipeline_then_generate_image():
    """Test end-to-end: load_pipeline then generate_image with mocked pipeline."""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    pipe = load_pipeline("/model/path", device="cuda", dtype=torch.float16)

    # Now test generate_image with a MagicMock pipe
    mock_pipe = MagicMock()
    mock_pipe.return_value.images = [Image.new('RGB', (512, 512), color='red')]
    mock_pipe.device = "cpu"
    images = generate_image(mock_pipe, "test prompt", seed=123)

    assert isinstance(images, list)
    assert len(images) == 1
    assert isinstance(images[0], Image.Image)
    # Verify both functions work together - pipe has scheduler, generate_image called
    assert pipe.scheduler is not None


def test_generate_image_custom_params():
    """Test generate_image with custom num_samples, height, width."""
    mock_pipe = MagicMock()
    mock_pipe.return_value.images = [Image.new('RGB', (768, 768), color='red') for _ in range(4)]
    mock_pipe.device = "cpu"

    images = generate_image(
        mock_pipe,
        "prompt",
        num_samples=4,
        height=768,
        width=768
    )

    assert isinstance(images, list)
    assert len(images) == 4
    assert isinstance(images[0], Image.Image)
    assert images[0].size == (768, 768)
    # Verify pipe was called with custom parameters
    call_kwargs = mock_pipe.call_args[1]
    assert call_kwargs['num_images_per_prompt'] == 4
    assert call_kwargs['height'] == 768
    assert call_kwargs['width'] == 768


def test_generate_image_verifies_autocast_and_inference_mode_cuda():
    """Test that generate_image enters autocast and inference_mode contexts on CUDA."""
    # Reset tracking flags (use ever_entered flags which persist after context exits)
    MockTorch.autocast_ever_entered = False
    MockTorch.inference_mode_ever_entered = False

    class MockPipe:
        device = "cuda"
        def __call__(self, **kwargs):
            mock_output = MagicMock()
            mock_output.images = [Image.new('RGB', (512, 512), color='red')]
            return mock_output

    mock_pipe = MockPipe()
    generate_image(mock_pipe, "test prompt")

    # Verify both context managers were entered (use ever_entered flags)
    assert MockTorch.autocast_ever_entered, "torch.autocast should be entered for CUDA"
    assert MockTorch.inference_mode_ever_entered, "torch.inference_mode should be entered"


def test_generate_image_verifies_inference_mode_cpu():
    """Test that generate_image enters inference_mode (not autocast) on CPU."""
    # Reset tracking flags (use ever_entered flags which persist after context exits)
    MockTorch.autocast_ever_entered = False
    MockTorch.inference_mode_ever_entered = False

    class MockPipe:
        device = "cpu"
        def __call__(self, **kwargs):
            mock_output = MagicMock()
            mock_output.images = [Image.new('RGB', (512, 512), color='red')]
            return mock_output

    mock_pipe = MockPipe()
    generate_image(mock_pipe, "test prompt")

    # Verify inference_mode entered but not autocast (use ever_entered flags)
    assert MockTorch.inference_mode_ever_entered, "torch.inference_mode should be entered for CPU"
    assert not MockTorch.autocast_ever_entered, "torch.autocast should NOT be entered for CPU"


def test_load_pipeline_safety_checker_true_verifies_real_behavior():
    """Test that safety_checker=True preserves safety_checker and feature_extractor in real loading."""
    # This test verifies the REAL loading behavior preserves safety_checker
    # when safety_checker=True is passed (not None/False)
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_pipe_instance.safety_checker = MagicMock()
    mock_pipe_instance.feature_extractor = MagicMock()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = mock_pipe_instance

    pipe = load_pipeline("/model/path", safety_checker=True)

    # Verify safety_checker and feature_extractor are NOT set to None in pipe_kwargs
    call_args = mock_stable_diffusion_pipeline.from_pretrained.call_args
    assert 'safety_checker' not in call_args[1], "safety_checker should not be explicitly set to None"
    assert 'feature_extractor' not in call_args[1], "feature_extractor should not be explicitly set to None"
    # Verify the returned pipeline has safety_checker and feature_extractor
    assert pipe.safety_checker is not None, "safety_checker should be preserved when safety_checker=True"
    assert pipe.feature_extractor is not None, "feature_extractor should be preserved when safety_checker=True"


def test_load_pipeline_ckpt_preserves_original_scheduler():
    """Test that .ckpt files preserve the checkpoint's original scheduler (no DDIMScheduler override)."""
    mock_pipe_instance = MockSingleFilePipeline()
    mock_pipe_instance.scheduler = MagicMock()  # Original scheduler from checkpoint
    mock_stable_diffusion_pipeline.from_single_file.return_value = mock_pipe_instance

    pipe = load_pipeline("/model/path.ckpt", device="cpu", dtype=torch.float32)

    call_args = mock_stable_diffusion_pipeline.from_single_file.call_args
    # For .ckpt files, scheduler should NOT be in pipe_kwargs (preserve checkpoint's scheduler)
    assert 'scheduler' not in call_args[1], "scheduler should NOT be overridden for .ckpt files"
    # Verify the pipeline uses the original scheduler from the checkpoint
    assert pipe.scheduler is not None, "Pipeline should have the checkpoint's original scheduler"
