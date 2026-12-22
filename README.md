# Anime Face Generation with a StyleGAN-inspired GAN

Generating novel 64×64 anime character faces with a small **StyleGAN-inspired generator** ("StyleGAN-lite"), compared against a **DCGAN** baseline, with three extensions:

1. **Truncation trick**: controls the trade-off between image fidelity and diversity.
2. **Perceptual loss**: frozen VGG16 features, adapted to unconditional generation.
3. **Interactive UI**: a Gradio app to explore the latent space (generation, interpolation, style mixing).

<!-- After training, add your figures here, e.g.:
![Generated faces](figures/fig_model_comparison.png)
![Truncation](figures/fig_truncation_StyleGAN-lite.png)
-->

| Notebook | Demo |
|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ovidiuteodor/anime-stylegan-lite/blob/main/anime_stylegan_lite.ipynb) | Hugging Face Space: *add link* |

## Results

FID (Fréchet Inception Distance) on 10,000 generated vs. 10,000 real images; **lower is better**.

<!-- Replace this table with the contents of figures/results_full.md -->
| Model | ψ | FID | Generator params | Epochs |
|---|---|---|---|---|
| DCGAN (baseline) | – | *to fill* | 3.8 M | 25 |
| StyleGAN-lite | 1.0 | *to fill* | 3.4 M | 25 |
| StyleGAN-lite | 0.7 | *to fill* | 3.4 M | 25 |
| StyleGAN-lite | 0.5 | *to fill* | 3.4 M | 25 |
| StyleGAN-lite + perceptual (λ=1.0) | 1.0 | *to fill* | 3.4 M | 25 |

## Method

**DCGAN baseline** (Radford et al., 2016): `z ∈ R^128` → 5 transposed convolutions with BatchNorm/ReLU → 64×64×3 image (tanh).

**StyleGAN-lite** (inspired by Karras et al., 2019):
- *Mapping network*: PixelNorm + 4 fully connected layers, `z ∈ R^128 → w ∈ R^128`.
- *Synthesis network*: learned constant 4×4×256 input, 5 blocks (4 → 8 → 16 → 32 → 64 px, channels 256, 256, 128, 64, 32), each block = [nearest upsample] + 2 × (3×3 conv → noise injection → LeakyReLU → AdaIN(w)).
- *AdaIN* (Huang & Belongie, 2017): `y = InstanceNorm(x) · (1 + γ(w)) + β(w)`.
- 10 style inputs → enables **style mixing** at inference.

**Discriminator**: the DCGAN discriminator, identical in all experiments, so the generator is the only thing that changes between the baseline and StyleGAN-lite.

**Truncation trick**: `w' = w̄ + ψ (w − w̄)`, where `w̄` is the mean of 10,000 mapped latents.

**Perceptual loss**: unconditional GANs have no paired target image, so instead of a per-image perceptual loss (Johnson et al., 2016) the generator matches the *batch-mean* VGG16 `relu3_3` feature maps of real images (perceptual feature matching, cf. Salimans et al., 2016):
`L_perc = ‖mean φ(G(z)) − mean φ(x)‖² / ‖mean φ(x)‖²`, `L_G = L_adv + λ · L_perc`.

## Hyperparameters

| Parameter | Value |
|---|---|
| Image size | 64 × 64 |
| z / w dimension | 128 / 128 |
| Batch size | 128 |
| Epochs | 25 |
| Optimiser | Adam, lr = 2·10⁻⁴, β = (0.5, 0.999), for G and D |
| Loss | non-saturating GAN loss (BCE with logits) |
| Augmentation | random horizontal flip |
| Perceptual loss | VGG16 (ImageNet) up to relu3_3, λ = 1.0 |
| FID | 10,000 real + 10,000 fake images, Inception-v3 (2048-d), torchmetrics |
| Seed | 42 |
| Hardware | Google Colab, NVIDIA T4 |

All values are defined in the `CFG` cell of the notebook.

## How to reproduce

1. Open the notebook in Colab (badge above).
2. `Runtime → Change runtime type → T4 GPU`.
3. `Runtime → Run all`. Allow access to Google Drive when asked: the dataset cache, checkpoints and figures are stored in `MyDrive/anime_gan_project/`.
4. The dataset is downloaded automatically from Kaggle with `kagglehub`. If Kaggle asks for authentication, add `KAGGLE_USERNAME` and `KAGGLE_KEY` as Colab secrets (key icon in the left sidebar).
5. If Colab disconnects, run all cells again: training resumes from the last checkpoint.

Optional: set `QUICK_TEST = True` in the configuration cell for a ~15-minute end-to-end test.

### Run the UI locally
```bash
pip install -r requirements.txt
python app.py          # needs stylegan_lite_G.pt (exported by the notebook) in this folder
```

## Repository structure

```
anime_stylegan_lite.ipynb   complete experiment (training, evaluation, figures, UI)
models.py                   DCGAN, StyleGAN-lite, discriminator, perceptual loss
app.py                      Gradio latent-space explorer
requirements.txt            dependencies for app.py
stylegan_lite_G.pt          trained generator weights (add after training)
figures/                    figures and result tables (add after training)
```

## Dataset

Anime Face Dataset: 63,565 cropped anime faces, by Spencer Churchill (splcher).
https://www.kaggle.com/datasets/splcher/animefacedataset

## References

- Goodfellow, I. et al. (2014). Generative Adversarial Nets. *NeurIPS*.
- Radford, A., Metz, L., Chintala, S. (2016). Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks. *ICLR*.
- Karras, T., Laine, S., Aila, T. (2019). A Style-Based Generator Architecture for Generative Adversarial Networks. *CVPR*.
- Huang, X., Belongie, S. (2017). Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization. *ICCV*.
- Brock, A., Donahue, J., Simonyan, K. (2019). Large Scale GAN Training for High Fidelity Natural Image Synthesis. *ICLR*.
- Johnson, J., Alahi, A., Fei-Fei, L. (2016). Perceptual Losses for Real-Time Style Transfer and Super-Resolution. *ECCV*.
- Simonyan, K., Zisserman, A. (2015). Very Deep Convolutional Networks for Large-Scale Image Recognition. *ICLR*.
- Salimans, T. et al. (2016). Improved Techniques for Training GANs. *NeurIPS*.
- Heusel, M. et al. (2017). GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium. *NeurIPS*.
- Abid, A. et al. (2019). Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild. *arXiv:1906.02569*.

## Acknowledgements

- The DCGAN baseline follows the "Generating Anime Faces with GANs" tutorial (Jovian, *Deep Learning with PyTorch: Zero to GANs*, part 7) and the PyTorch DCGAN example.
