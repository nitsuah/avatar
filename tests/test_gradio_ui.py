"""
Tests for Gradio UI module.
"""

import sys
from unittest.mock import patch, MagicMock
import pytest


# test_inference installs the torch/diffusers/transformers mocks and imports
# avatar.inference. Reuse them: a second set would not rebind the names
# avatar.inference and avatar.ui hold, and breaks the later test modules.
from test_inference import torch  # noqa: F401

# Always stub gradio: these tests assert on the component constructor calls.
mock_gradio = MagicMock()
mock_gr_blocks = MagicMock()
mock_gr_textbox = MagicMock()
mock_gr_slider = MagicMock()
mock_gr_number = MagicMock()
mock_gr_button = MagicMock()
mock_gr_image = MagicMock()
mock_gr_markdown = MagicMock()
mock_gr_row = MagicMock()
mock_gr_column = MagicMock()


class FakeGradioError(Exception):
    """Stand-in for gr.Error."""


mock_gradio.Blocks = mock_gr_blocks
mock_gradio.Textbox = mock_gr_textbox
mock_gradio.Slider = mock_gr_slider
mock_gradio.Number = mock_gr_number
mock_gradio.Button = mock_gr_button
mock_gradio.Image = mock_gr_image
mock_gradio.Markdown = mock_gr_markdown
mock_gradio.Row = mock_gr_row
mock_gradio.Column = mock_gr_column
mock_gradio.Error = FakeGradioError

sys.modules['gradio'] = mock_gradio

# Now import after mocking
from avatar.gradio_ui import create_gradio_app, main


def setup_mocks():
    """Reset and configure all mocks for a fresh test."""
    mock_gr_blocks.reset_mock()
    mock_gr_row.reset_mock()
    mock_gr_column.reset_mock()
    mock_gr_textbox.reset_mock()
    mock_gr_slider.reset_mock()
    mock_gr_number.reset_mock()
    mock_gr_button.reset_mock()
    mock_gr_image.reset_mock()
    mock_gr_markdown.reset_mock()

    mock_gr_blocks.return_value.__enter__.return_value = mock_gr_blocks
    mock_gr_row.return_value.__enter__.return_value = mock_gr_row
    mock_gr_column.return_value.__enter__.return_value = mock_gr_column


def test_create_gradio_app_returns_blocks():
    setup_mocks()
    app = create_gradio_app("/model/path")
    assert isinstance(app, MagicMock)
    mock_gr_blocks.assert_called_once()


def test_generate_fn_calls_generator_with_correct_args():
    with patch('avatar.gradio_ui.AvatarGenerator') as mock_gen_class:
        mock_generator = MagicMock()
        mock_generator.generate.return_value = "test_image"
        mock_gen_class.return_value = mock_generator

        setup_mocks()
        app = create_gradio_app("/model/path")

        # Get the generate_fn from the click handler
        click_call = mock_gr_button.return_value.click.call_args
        generate_fn = click_call.kwargs.get('fn') if click_call else None

        assert generate_fn is not None, "Click handler function not found"

        result = generate_fn(
            "test prompt",
            "negative prompt",
            7.5,
            50,
            512,
            512,
            42
        )
        mock_generator.generate.assert_called_once_with(
            prompt="test prompt",
            negative_prompt="negative prompt",
            guidance_scale=7.5,
            num_inference_steps=50,
            height=512,
            width=512,
            seed=42
        )
        assert result == "test_image"


def test_seed_negative_one_passes_none():
    with patch('avatar.gradio_ui.AvatarGenerator') as mock_gen_class:
        mock_generator = MagicMock()
        mock_generator.generate.return_value = "test_image"
        mock_gen_class.return_value = mock_generator

        setup_mocks()
        app = create_gradio_app("/model/path")

        click_call = mock_gr_button.return_value.click.call_args
        generate_fn = click_call.kwargs.get('fn') if click_call else None

        assert generate_fn is not None, "Click handler function not found"

        result = generate_fn("prompt", "neg", 7.5, 50, 512, 512, -1)
        mock_generator.generate.assert_called_once()
        args, kwargs = mock_generator.generate.call_args
        assert kwargs.get('seed') is None
        assert result == "test_image"


def test_seed_cleared_passes_none():
    with patch('avatar.gradio_ui.AvatarGenerator') as mock_gen_class:
        mock_generator = MagicMock()
        mock_generator.generate.return_value = "test_image"
        mock_gen_class.return_value = mock_generator

        setup_mocks()
        create_gradio_app("/model/path")

        click_call = mock_gr_button.return_value.click.call_args
        generate_fn = click_call.kwargs.get('fn') if click_call else None

        assert generate_fn is not None, "Click handler function not found"

        result = generate_fn("prompt", "neg", 7.5, 50, 512, 512, None)
        mock_generator.generate.assert_called_once()
        args, kwargs = mock_generator.generate.call_args
        assert kwargs.get('seed') is None
        assert result == "test_image"


def test_seed_non_numeric_passes_none():
    with patch('avatar.gradio_ui.AvatarGenerator') as mock_gen_class:
        mock_generator = MagicMock()
        mock_generator.generate.return_value = "test_image"
        mock_gen_class.return_value = mock_generator

        setup_mocks()
        create_gradio_app("/model/path")

        click_call = mock_gr_button.return_value.click.call_args
        generate_fn = click_call.kwargs.get('fn') if click_call else None

        assert generate_fn is not None, "Click handler function not found"

        result = generate_fn("prompt", "neg", 7.5, 50, 512, 512, "abc")
        mock_generator.generate.assert_called_once()
        args, kwargs = mock_generator.generate.call_args
        assert kwargs.get('seed') is None
        assert result == "test_image"


def test_generate_fn_returns_error_on_exception():
    with patch('avatar.gradio_ui.AvatarGenerator') as mock_gen_class:
        mock_generator = MagicMock()
        mock_generator.generate.side_effect = RuntimeError("CUDA OOM")
        mock_gen_class.return_value = mock_generator

        setup_mocks()
        app = create_gradio_app("/model/path")

        click_call = mock_gr_button.return_value.click.call_args
        generate_fn = click_call.kwargs.get('fn') if click_call else None

        assert generate_fn is not None, "Click handler function not found"

        with pytest.raises(FakeGradioError, match="CUDA OOM"):
            generate_fn("prompt", "neg", 7.5, 50, 512, 512, 42)


def test_main_calls_launch_with_correct_args():
    with patch('sys.argv', ['prog', '/model/path', '--device', 'cpu', '--port', '7860']):
        with patch('avatar.gradio_ui.create_gradio_app') as mock_create:
            mock_app = MagicMock()
            mock_create.return_value = mock_app
            main()
            mock_app.launch.assert_called_once_with(server_name="127.0.0.1", server_port=7860, share=False)


def test_main_host_override_binds_all_interfaces():
    with patch('sys.argv', ['prog', '/model/path', '--host', '0.0.0.0']):
        with patch('avatar.gradio_ui.create_gradio_app') as mock_create:
            mock_app = MagicMock()
            mock_create.return_value = mock_app
            main()
            mock_app.launch.assert_called_once_with(server_name="0.0.0.0", server_port=7860, share=False)


def test_main_with_share_calls_launch_share():
    with patch('sys.argv', ['prog', '/model/path', '--share']):
        with patch('avatar.gradio_ui.create_gradio_app') as mock_create:
            mock_app = MagicMock()
            mock_create.return_value = mock_app
            main()
            mock_app.launch.assert_called_once_with(server_name="127.0.0.1", server_port=7860, share=True)


def test_device_parameter_passed():
    with patch('avatar.gradio_ui.AvatarGenerator') as mock_gen_class:
        mock_generator = MagicMock()
        mock_gen_class.return_value = mock_generator

        setup_mocks()
        app = create_gradio_app("/model/path", device="cuda")
        mock_gen_class.assert_called_once_with(model_path="/model/path", device="cuda")


def test_app_has_all_inputs_and_output():
    setup_mocks()
    app = create_gradio_app("/model/path")

    # Verify all components were created
    mock_gr_textbox.assert_any_call(
        label="Prompt",
        placeholder="photo of nitsuah man, highly detailed, 8k, uhd, studio lighting, beautiful",
        lines=3,
    )
    mock_gr_textbox.assert_any_call(
        label="Negative Prompt",
        placeholder="ugly, deformed, blurry, low quality, bad anatomy",
        lines=2,
    )
    mock_gr_slider.assert_any_call(
        minimum=1.0, maximum=20.0, value=7.5, step=0.5, label="Guidance Scale"
    )
    mock_gr_slider.assert_any_call(
        minimum=1, maximum=100, value=50, step=1, label="Inference Steps"
    )
    mock_gr_slider.assert_any_call(
        minimum=256, maximum=1024, value=512, step=64, label="Height"
    )
    mock_gr_slider.assert_any_call(
        minimum=256, maximum=1024, value=512, step=64, label="Width"
    )
    mock_gr_number.assert_any_call(
        label="Seed (-1 for random)",
        value=-1,
        precision=0,
    )
    mock_gr_image.assert_any_call(label="Generated Image", type="pil")
    mock_gr_button.assert_any_call("Generate", variant="primary")
