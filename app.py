import os
import torch
import gradio as gr
from PIL import Image
from torchvision.utils import make_grid

from models import StyleGANLiteGenerator


def to_pil(x, nrow=8, scale=3):
    grid = make_grid((x.clamp(-1, 1) + 1) / 2, nrow=nrow, padding=2, pad_value=1.0)
    arr = (grid.permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    img = Image.fromarray(arr)
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def build_demo(G, device="cpu"):
    G = G.to(device).eval()

    def z_from_seed(seed, n=1):
        g = torch.Generator().manual_seed(int(seed))
        return torch.randn(n, G.z_dim, generator=g).to(device)

    @torch.no_grad()
    def generate(seed, psi, n):
        n = int(n)
        torch.manual_seed(int(seed))
        x = G(z_from_seed(seed, n), psi=psi)
        return to_pil(x, nrow=min(n, 8))

    @torch.no_grad()
    def interpolate(seed_a, seed_b, psi, steps):
        steps = int(steps)
        w_a = G.truncate(G.mapping(z_from_seed(seed_a)), psi)
        w_b = G.truncate(G.mapping(z_from_seed(seed_b)), psi)
        alphas = torch.linspace(0, 1, steps, device=device).view(-1, 1)
        ws = w_a + alphas * (w_b - w_a)
        torch.manual_seed(0)
        return to_pil(G.synthesis(ws), nrow=steps)

    @torch.no_grad()
    def style_mix(seed_a, seed_b, crossover, psi):
        crossover = int(crossover)
        w_a = G.truncate(G.mapping(z_from_seed(seed_a)), psi)
        w_b = G.truncate(G.mapping(z_from_seed(seed_b)), psi)
        ws = w_a.unsqueeze(1).repeat(1, G.num_ws, 1)
        ws[:, crossover:] = w_b.unsqueeze(1)
        torch.manual_seed(0)
        x = torch.cat([G.synthesis(w_a), G.synthesis(w_b), G.synthesis(ws)])
        return to_pil(x, nrow=3, scale=4)

    with gr.Blocks(title="Anime Face Generator - StyleGAN-lite") as demo:
        gr.Markdown("# Anime Face Generator (StyleGAN-lite)\n"
                    "Explore the latent space of a small StyleGAN-inspired GAN trained on the Anime Face Dataset.")
        with gr.Tab("Generate"):
            with gr.Row():
                seed = gr.Slider(0, 10000, value=42, step=1, label="Seed")
                psi = gr.Slider(0.0, 1.0, value=0.7, step=0.05, label="Truncation ψ (low = typical, high = diverse)")
                n = gr.Slider(1, 32, value=16, step=1, label="Number of faces")
            out = gr.Image(label="Generated faces")
            for c in (seed, psi, n):
                c.change(generate, [seed, psi, n], out)
            demo.load(generate, [seed, psi, n], out)
        with gr.Tab("Interpolate"):
            with gr.Row():
                sa = gr.Slider(0, 10000, value=1, step=1, label="Seed A")
                sb = gr.Slider(0, 10000, value=2, step=1, label="Seed B")
                psi2 = gr.Slider(0.0, 1.0, value=0.7, step=0.05, label="Truncation ψ")
                steps = gr.Slider(3, 12, value=8, step=1, label="Steps")
            out2 = gr.Image(label="A → B")
            for c in (sa, sb, psi2, steps):
                c.change(interpolate, [sa, sb, psi2, steps], out2)
        with gr.Tab("Style mixing"):
            gr.Markdown("Left: face A · Middle: face B · Right: coarse styles (pose, face shape) from A, "
                        "fine styles (colours, details) from B. Lower crossover = more of B.")
            with gr.Row():
                ma = gr.Slider(0, 10000, value=10, step=1, label="Seed A")
                mb = gr.Slider(0, 10000, value=20, step=1, label="Seed B")
                cross = gr.Slider(1, G.num_ws - 1, value=4, step=1, label="Crossover layer")
                psi3 = gr.Slider(0.0, 1.0, value=0.7, step=0.05, label="Truncation ψ")
            out3 = gr.Image(label="A | B | mix")
            for c in (ma, mb, cross, psi3):
                c.change(style_mix, [ma, mb, cross, psi3], out3)
    return demo


if __name__ == "__main__":
    weights = os.environ.get("WEIGHTS", "stylegan_lite_G.pt")
    G = StyleGANLiteGenerator()
    G.load_state_dict(torch.load(weights, map_location="cpu"))
    build_demo(G).launch()
