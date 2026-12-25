"""
Tests for avatar UI module.
"""

from unittest.mock import MagicMock

from PIL import Image
import pytest

# test_inference installs the torch/diffusers mocks and imports avatar.inference.
# Reuse them: a second set would not rebind the names avatar.inference holds.
from test_inference import (
    MockStableDiffusionPipeline,
    _make_fake_loader,
    mock_clip_image_processor,
    mock_safety_checker_class,
    mock_stable_diffusion_pipeline,
    torch,
)
from avatar.ui import AvatarGenerator


@pytest.fixture(autouse=True)
def cuda_stub(monkeypatch):
    """AvatarGenerator.unload() asks torch.cuda; the shared torch mock has none."""
    cuda = MagicMock()
    cuda.is_available.return_value = False
    monkeypatch.setattr(torch, "cuda", cuda, raising=False)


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
