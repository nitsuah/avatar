"""
Gradio web UI for DreamBooth-trained avatar generation.

Provides create_gradio_app() to build a Blocks interface using AvatarGenerator
for single-image generation with configurable parameters.
"""

import gradio as gr
from avatar.ui import AvatarGenerator


def create_gradio_app(model_path: str, device: str = "cuda") -> gr.Blocks:
    """
    Build a Gradio Blocks interface for avatar image generation.

    Args:
        model_path: Path to trained model directory or .ckpt file.
        device: Device to load pipeline on ("cuda" or "cpu").

    Returns:
        Configured gr.Blocks app ready to launch.
    """
    generator = AvatarGenerator(model_path=model_path, device=device)

    def generate_fn(
        prompt: str,
        negative_prompt: str,
        guidance_scale: float,
        steps: int,
        height: int,
        width: int,
        seed: int,
    ):
        try:
            return generator.generate(
                prompt=prompt,
                negative_prompt=negative_prompt,
                guidance_scale=guidance_scale,
                num_inference_steps=steps,
                height=height,
                width=width,
                seed=int(seed) if isinstance(seed, (int, float)) and seed >= 0 else None,
            )
        except Exception as e:
            # gr.Image treats a returned string as a file path, so surface the
            # failure as a Gradio error instead of an invalid image result.
            raise gr.Error(f"Generation failed: {e}") from e

    with gr.Blocks(title="Avatar Generator") as app:
        gr.Markdown("## Avatar Generator\nGenerate images from your trained DreamBooth model.")
        with gr.Row():
            with gr.Column(scale=2):
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="photo of nitsuah man, highly detailed, 8k, uhd, studio lighting, beautiful",
                    lines=3,
                )
                negative_prompt = gr.Textbox(
                    label="Negative Prompt",
                    placeholder="ugly, deformed, blurry, low quality, bad anatomy",
                    lines=2,
                )
                with gr.Row():
                    guidance_scale = gr.Slider(
                        minimum=1.0, maximum=20.0, value=7.5, step=0.5, label="Guidance Scale"
                    )
                    steps = gr.Slider(
                        minimum=1, maximum=100, value=50, step=1, label="Inference Steps"
                    )
                with gr.Row():
                    height = gr.Slider(
                        minimum=256, maximum=1024, value=512, step=64, label="Height"
                    )
                    width = gr.Slider(
                        minimum=256, maximum=1024, value=512, step=64, label="Width"
                    )
                seed = gr.Number(
                    label="Seed (-1 for random)",
                    value=-1,
                    precision=0,
                )
                generate_btn = gr.Button("Generate", variant="primary")
            with gr.Column(scale=1):
                output = gr.Image(label="Generated Image", type="pil")
        generate_btn.click(
            fn=generate_fn,
            inputs=[prompt, negative_prompt, guidance_scale, steps, height, width, seed],
            outputs=output,
        )
    return app


def main():
    """Entry point for running the Gradio app directly."""
    import argparse

    parser = argparse.ArgumentParser(description="Launch Avatar Generator Gradio UI")
    parser.add_argument("model_path", help="Path to trained model directory or .ckpt file")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Device to run on")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind (default loopback; pass 0.0.0.0 for network access)",
    )
    parser.add_argument("--port", type=int, default=7860, help="Port to bind")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    app = create_gradio_app(args.model_path, args.device)
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
