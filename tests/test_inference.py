"""
Tests for avatar inference module.
"""

import json
import random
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


def test_load_pipeline_cuda_float16():
    """Test loading pipeline with cuda and float16."""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = (
        mock_pipe_instance
    )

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

    pipe = load_pipeline("/model/path.ckpt", device="cpu", dtype=torch.float32)

    call_args = mock_stable_diffusion_pipeline.from_single_file.call_args
    assert call_args[0] == ("/model/path.ckpt",)
    assert call_args[1]['torch_dtype'] == torch.float32
    assert call_args[1]['safety_checker'] is None
    assert call_args[1]['feature_extractor'] is None
    # For .ckpt files, scheduler should NOT be overridden (from_single_file
    # selects it)
    assert (
        'scheduler' not in call_args[1]
    ), "scheduler should NOT be overridden for .ckpt files"
    assert pipe.scheduler is not None
    assert pipe.device == "cpu"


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


@pytest.mark.parametrize(
    "model_path, loader_name",
    [
        ("/model/path", "from_pretrained"),
        ("/model/path.ckpt", "from_single_file"),
    ],
)
@pytest.mark.parametrize(
    "safety_checker, keeps_checker",
    [(True, True), (False, False), (None, False)],
)
def test_load_pipeline_safety_checker_kwargs(
    model_path, loader_name, safety_checker, keeps_checker
):
    """safety_checker=True keeps the checker; False/None pass None.

    False/None pass safety_checker=None to the loader. For .ckpt files, True
    must pass explicitly loaded checker components because
    from_single_file does not load them on its own.
    """
    is_ckpt = loader_name == "from_single_file"
    loader = getattr(mock_stable_diffusion_pipeline, loader_name)
    loader.reset_mock()
    mock_safety_checker_class.from_pretrained.reset_mock()
    mock_clip_image_processor.from_pretrained.reset_mock()
    loader.side_effect = _make_fake_loader(
        loads_checker_by_default=not is_ckpt
    )
    try:
        pipe = load_pipeline(
            model_path, device="cpu", safety_checker=safety_checker
        )
    finally:
        loader.side_effect = None

    kwargs = loader.call_args.kwargs
    assert "requires_safety_checker" not in kwargs
    if keeps_checker and is_ckpt:
        mock_safety_checker_class.from_pretrained.assert_called_once_with(
            "CompVis/stable-diffusion-safety-checker",
            torch_dtype=torch.float32,
        )
        mock_clip_image_processor.from_pretrained.assert_called_once_with(
            "CompVis/stable-diffusion-safety-checker"
        )
        assert (
            kwargs["safety_checker"]
            is mock_safety_checker_class.from_pretrained.return_value
        )
        assert (
            kwargs["feature_extractor"]
            is mock_clip_image_processor.from_pretrained.return_value
        )
        assert (
            pipe.safety_checker
            is mock_safety_checker_class.from_pretrained.return_value
        )
        assert (
            pipe.feature_extractor
            is mock_clip_image_processor.from_pretrained.return_value
        )
    elif keeps_checker:
        assert "safety_checker" not in kwargs
        assert "feature_extractor" not in kwargs
        assert pipe.safety_checker is not None
        assert pipe.feature_extractor is not None
        mock_safety_checker_class.from_pretrained.assert_not_called()
        mock_clip_image_processor.from_pretrained.assert_not_called()
    else:
        assert "safety_checker" in kwargs and kwargs["safety_checker"] is None
        assert (
            "feature_extractor" in kwargs
            and kwargs["feature_extractor"] is None
        )
        assert pipe.safety_checker is None
        assert pipe.feature_extractor is None
        mock_safety_checker_class.from_pretrained.assert_not_called()
        mock_clip_image_processor.from_pretrained.assert_not_called()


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
    # generator.device may be a string or torch.device; just verify it's
    # not None
    assert call_kwargs['generator'].device == 'cpu'


class _DrawingPipe:
    """Pipeline double whose output depends on the supplied generator."""

    device = "cpu"

    def __call__(self, **kwargs):
        generator = kwargs["generator"]
        self.last_draws = [generator.draw() for _ in range(5)]
        output = MagicMock()
        output.images = [Image.new('RGB', (8, 8))]
        return output


def test_generate_image_same_seed_reproducible():
    """Same seed gives identical draws across generate_image calls.

    A different seed gives different draws.
    """
    pipe = _DrawingPipe()
    generate_image(pipe, "prompt", seed=1234)
    first = pipe.last_draws
    generate_image(pipe, "prompt", seed=1234)
    second = pipe.last_draws
    generate_image(pipe, "prompt", seed=4321)
    other = pipe.last_draws

    assert first == second
    assert first != other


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
    """Test generate_image with defaults calls pipe with expected params."""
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
    """Test end-to-end: load_pipeline then generate_image with a mock."""
    mock_pipe_instance = MockStableDiffusionPipeline()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = (
        mock_pipe_instance
    )

    pipe = load_pipeline("/model/path", device="cuda", dtype=torch.float16)
    images = generate_image(pipe, "test prompt", seed=123)

    assert isinstance(images, list)
    assert len(images) == 1
    assert isinstance(images[0], Image.Image)
    # generate_image ran on the loaded pipeline, with a generator on its
    # device and the requested seed
    assert len(pipe.calls) == 1
    generator = pipe.calls[0]["generator"]
    assert generator.device == "cuda"
    assert generator._seed == 123
    assert pipe.scheduler is not None


def test_generate_image_custom_params():
    """Test generate_image with custom num_samples, height, width."""
    mock_pipe = MagicMock()
    mock_pipe.return_value.images = [
        Image.new('RGB', (768, 768), color='red') for _ in range(4)
    ]
    mock_pipe.device = "cpu"

    images = generate_image(
        mock_pipe,
        "a portrait of sks person",
        negative_prompt="blurry, low quality",
        num_samples=4,
        guidance_scale=9.0,
        num_inference_steps=30,
        height=768,
        width=768,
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
    call_prompt = (
        mock_pipe.call_args[0][0]
        if mock_pipe.call_args[0]
        else call_kwargs['prompt']
    )
    assert call_prompt == "a portrait of sks person"
    assert call_kwargs['negative_prompt'] == "blurry, low quality"
    assert call_kwargs['guidance_scale'] == 9.0
    assert call_kwargs['num_inference_steps'] == 30


def test_generate_image_verifies_autocast_and_inference_mode_cuda():
    """Test that generate_image enters autocast and inference_mode on CUDA."""
    # Reset tracking flags (use ever_entered flags, which persist after
    # context exits)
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
    assert (
        MockTorch.autocast_ever_entered
    ), "torch.autocast should be entered for CUDA"
    assert (
        MockTorch.inference_mode_ever_entered
    ), "torch.inference_mode should be entered"


def test_generate_image_verifies_inference_mode_cpu():
    """Test that generate_image enters inference_mode (not autocast) on CPU."""
    # Reset tracking flags (use ever_entered flags, which persist after
    # context exits)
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
    assert (
        MockTorch.inference_mode_ever_entered
    ), "torch.inference_mode should be entered for CPU"
    assert (
        not MockTorch.autocast_ever_entered
    ), "torch.autocast should NOT be entered for CPU"


def test_load_pipeline_ckpt_keeps_from_single_file_scheduler():
    """Test that .ckpt files get no DDIMScheduler override.

    The scheduler selected by from_single_file is used.
    """
    mock_pipe_instance = MockSingleFilePipeline()
    mock_pipe_instance.scheduler = (
        MagicMock()
    )  # Scheduler selected by from_single_file
    mock_stable_diffusion_pipeline.from_single_file.return_value = (
        mock_pipe_instance
    )

    pipe = load_pipeline("/model/path.ckpt", device="cpu", dtype=torch.float32)

    call_args = mock_stable_diffusion_pipeline.from_single_file.call_args
    # For .ckpt files, scheduler should NOT be in pipe_kwargs
    # (from_single_file selects it)
    assert (
        'scheduler' not in call_args[1]
    ), "scheduler should NOT be overridden for .ckpt files"
    # Verify the pipeline keeps the scheduler selected by from_single_file
    assert (
        pipe.scheduler is not None
    ), "Pipeline should keep the scheduler selected by from_single_file"


@pytest.mark.parametrize(
    "device, expected_autocast", [("cuda:0", "cuda"), ("cpu", None)]
)
def test_generate_image_enters_patched_autocast_and_inference_mode(
    device, expected_autocast
):
    """Patch torch.autocast/inference_mode and check generate_image.

    generate_image must enter them with the right device_type.
    """
    autocast = MagicMock(name="autocast")
    inference_mode = MagicMock(name="inference_mode")
    pipe = MagicMock()
    pipe.device = device
    pipe.return_value.images = [Image.new('RGB', (8, 8))]

    with patch.object(torch, "autocast", autocast), patch.object(
        torch, "inference_mode", inference_mode
    ):
        generate_image(pipe, "prompt")

    inference_mode.assert_called_once_with()
    inference_mode.return_value.__enter__.assert_called_once()
    inference_mode.return_value.__exit__.assert_called_once()
    if expected_autocast:
        autocast.assert_called_once_with(expected_autocast)
        autocast.return_value.__enter__.assert_called_once()
        autocast.return_value.__exit__.assert_called_once()
    else:
        autocast.assert_not_called()
    pipe.assert_called_once()


@pytest.mark.parametrize(
    "model_path, loader_name",
    [
        ("/model/path", "from_pretrained"),
        ("/model/path.ckpt", "from_single_file"),
    ],
)
def test_load_pipeline_custom_scheduler_is_passed_to_loader(
    model_path, loader_name
):
    """An explicit scheduler overrides the default for folders and .ckpt."""
    loader = getattr(mock_stable_diffusion_pipeline, loader_name)
    loader.reset_mock()
    loader.return_value = MockStableDiffusionPipeline()
    custom_scheduler = MagicMock(name="custom_scheduler")

    load_pipeline(model_path, device="cpu", scheduler=custom_scheduler)

    assert loader.call_args.kwargs["scheduler"] is custom_scheduler


def test_load_pipeline_default_scheduler_is_ddim_for_folders():
    """Without a scheduler argument, diffusers folders get DDIMScheduler.

    It is built from the folder's scheduler config so prediction_type
    (e.g. v_prediction) is preserved, not from hardcoded defaults.
    """
    mock_ddim_scheduler.reset_mock()
    mock_stable_diffusion_pipeline.from_pretrained.return_value = (
        MockStableDiffusionPipeline()
    )

    load_pipeline("/model/path", device="cpu")

    mock_ddim_scheduler.from_pretrained.assert_called_once_with(
        "/model/path", subfolder="scheduler"
    )
    mock_ddim_scheduler.assert_not_called()
    kwargs = mock_stable_diffusion_pipeline.from_pretrained.call_args.kwargs
    assert (
        kwargs["scheduler"] is mock_ddim_scheduler.from_pretrained.return_value
    )


@pytest.mark.parametrize("has_checker", [False, True])
def test_load_pipeline_folder_with_null_safety_components(
    has_checker, tmp_path
):
    """safety_checker=True fills null folder components, keeps present ones."""
    mock_safety_checker_class.from_pretrained.reset_mock()
    mock_clip_image_processor.from_pretrained.reset_mock()
    existing = MagicMock(name="existing_checker")
    checker_entry = (
        ["stable_diffusion", "StableDiffusionSafetyChecker"]
        if has_checker
        else [None, None]
    )
    (tmp_path / "model_index.json").write_text(
        json.dumps(
            {
                "safety_checker": checker_entry,
                "feature_extractor": [None, None],
            }
        )
    )

    def _loader(*args, **kwargs):
        # Like diffusers 0.30: a kept checker needs a feature extractor.
        if has_checker and kwargs.get("feature_extractor") is None:
            raise ValueError("feature_extractor required with safety_checker")
        pipe = MockStableDiffusionPipeline()
        pipe.safety_checker = existing if has_checker else None
        pipe.feature_extractor = kwargs.get("feature_extractor")
        return pipe

    mock_stable_diffusion_pipeline.from_pretrained.side_effect = _loader
    try:
        pipe = load_pipeline(str(tmp_path), device="cpu", safety_checker=True)
    finally:
        mock_stable_diffusion_pipeline.from_pretrained.side_effect = None

    loaded = mock_safety_checker_class.from_pretrained.return_value
    if has_checker:
        assert pipe.safety_checker is existing
    else:
        assert pipe.safety_checker is loaded
    assert (
        pipe.feature_extractor
        is mock_clip_image_processor.from_pretrained.return_value
    )
