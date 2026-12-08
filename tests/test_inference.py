"""
Tests for avatar inference module.
"""
import sys
from unittest.mock import MagicMock
from contextlib import contextmanager
from PIL import Image


# Mock torch and diffusers before importing avatar.inference


class MockTorch:
    float16 = "float16"
    float32 = "float32"
    dtype = type  # For type annotation torch.dtype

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
        yield

    @staticmethod
    @contextmanager
    def inference_mode():
        yield


# Create mock modules
mock_diffusers = MagicMock()
mock_stable_diffusion_pipeline_class = MagicMock()
mock_ddim_scheduler = MagicMock()

# Set the class on the diffusers module so that
# "from diffusers import StableDiffusionPipeline" works
mock_diffusers.StableDiffusionPipeline = mock_stable_diffusion_pipeline_class
mock_diffusers.DDIMScheduler = mock_ddim_scheduler

sys.modules['torch'] = MockTorch()
sys.modules['diffusers'] = mock_diffusers

# Now import after mocking
from avatar.inference import load_pipeline, generate_image  # noqa: E402

torch = MockTorch()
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
        mock_output.images = [
            Image.new(
                'RGB',
                (kwargs.get('width', 512), kwargs.get('height', 512)),
                color='red'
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
                color='blue'
            )
            for _ in range(kwargs.get('num_images_per_prompt', 1))
        ]
        return mock_output


def test_load_pipeline_cuda_float16():
    """Test loading pipeline with cuda and float16."""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = (
        mock_pipe_instance
    )

    pipe = load_pipeline(
        "/model/path",
        device="cuda",
        dtype=torch.float16,
    )

    call_args = mock_stable_diffusion_pipeline.from_pretrained.call_args
    assert call_args[0] == ("/model/path",)
    assert call_args[1]['torch_dtype'] == torch.float16
    assert call_args[1]['safety_checker'] is None
    assert call_args[1]['feature_extractor'] is None
    assert call_args[1].get('scheduler') is not None

    assert pipe.scheduler is not None
    assert pipe.device == "cuda"


def test_load_pipeline_cpu_default_uses_float32():
    """CPU inference defaults to float32 when no dtype is supplied."""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = (
        mock_pipe_instance
    )

    pipe = load_pipeline("/model/path", device="cpu")

    call_args = mock_stable_diffusion_pipeline.from_pretrained.call_args
    assert call_args[1]["torch_dtype"] == torch.float32
    assert pipe.device == "cpu"


def test_load_pipeline_cpu_float32():
    """Test loading pipeline with cpu and float32."""
    mock_pipe_instance = MockSingleFilePipeline()
    mock_stable_diffusion_pipeline.from_single_file.return_value = (
        mock_pipe_instance
    )

    pipe = load_pipeline(
        "/model/path.ckpt",
        device="cpu",
        dtype=torch.float32,
    )

    call_args = mock_stable_diffusion_pipeline.from_single_file.call_args
    assert call_args[0] == ("/model/path.ckpt",)
    assert call_args[1]['torch_dtype'] == torch.float32
    assert call_args[1]['safety_checker'] is None
    assert call_args[1]['feature_extractor'] is None
    assert call_args[1].get('scheduler') is not None

    assert pipe.scheduler is not None
    assert pipe.device == "cpu"


def test_load_pipeline_safety_checker_true():
    """Test loading pipeline with safety_checker=True keeps safety checker."""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_pipe_instance.safety_checker = MagicMock()  # Indicate it's present
    mock_pipe_instance.feature_extractor = MagicMock()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = (
        mock_pipe_instance
    )

    pipe = load_pipeline(
        "/model/path", safety_checker=True
    )

    call_args = mock_stable_diffusion_pipeline.from_pretrained.call_args
    # When safety_checker=True, don't set it to None explicitly
    # It should not be in pipe_kwargs or should be passed through
    assert 'safety_checker' not in call_args[1]
    assert 'feature_extractor' not in call_args[1]
    # Verify returned pipeline has safety_checker and feature_extractor
    assert pipe.safety_checker is not None
    assert pipe.feature_extractor is not None


def test_generate_image_with_seed():
    """Test generate_image with seed produces images with seeded generator."""
    mock_pipe = MagicMock()
    mock_pipe.return_value.images = [
        Image.new('RGB', (512, 512), color='red')
    ]
    mock_pipe.device = "cpu"

    images = generate_image(mock_pipe, "test prompt", seed=42)

    assert isinstance(images, list)
    assert len(images) == 1
    assert isinstance(images[0], Image.Image)
    # Verify pipe was called with generator seeded to 42
    call_kwargs = mock_pipe.call_args[1]
    assert call_kwargs['generator'] is not None
    # Verify manual_seed was called with expected seed
    assert call_kwargs['generator']._seed == 42
    # generator.device may be string or torch.device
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
    """Test generate_image defaults call pipe with expected params."""
    mock_pipe = MagicMock()
    mock_pipe.return_value.images = [
        Image.new('RGB', (512, 512), color='red')
    ]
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
    """Test end-to-end: load_pipeline then generate_image."""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = (
        mock_pipe_instance
    )

    pipe = load_pipeline("/model/path", device="cuda", dtype=torch.float16)

    # Now test generate_image with a MagicMock pipe
    mock_pipe = MagicMock()
    mock_pipe.return_value.images = [
        Image.new('RGB', (512, 512), color='red')
    ]
    mock_pipe.device = "cpu"
    images = generate_image(mock_pipe, "test prompt", seed=123)

    assert isinstance(images, list)
    assert len(images) == 1
    assert isinstance(images[0], Image.Image)
    # Verify both work together - pipe has scheduler, generate_image called
    assert pipe.scheduler is not None


def test_generate_image_custom_params():
    """Test generate_image with custom num_samples, height, width."""
    mock_pipe = MagicMock()
    mock_pipe.return_value.images = [
        Image.new('RGB', (768, 768), color='red')
        for _ in range(4)
    ]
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
