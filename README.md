# Anime Face Generation with a StyleGAN-inspired GAN

Generating novel 64×64 anime character faces with a small **StyleGAN-inspired generator** ("StyleGAN-lite"), compared against a **DCGAN** baseline, with three extensions:

1. **Truncation trick**: controls the trade-off between image fidelity and diversity.
2. **Perceptual loss**: frozen VGG16 features, adapted to unconditional generation.
3. **Interactive UI**: a Gradio app to explore the latent space (generation, interpolation, style mixing).

![Samples from the three models](figures/fig_model_comparison.png)

| Notebook | Demo |
|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ovidiuteodor/anime-stylegan-lite/blob/main/anime_stylegan_lite.ipynb) | `python app.py` (see below) |

## Results

FID (Fréchet Inception Distance) on 10,000 generated vs. 10,000 real images; **lower is better**.

| Model | ψ | FID ↓ | Generator params | Epochs | Training time (T4) |
|---|---|---|---|---|---|
| DCGAN (baseline) | – | **55.85** | 3.81 M | 25 | 42 min |
| StyleGAN-lite | 1.0 | 119.41 | 3.39 M | 25 | 59 min |
| StyleGAN-lite | 0.7 | 128.71 | 3.39 M | 25 | 59 min |
| StyleGAN-lite | 0.5 | 141.49 | 3.39 M | 25 | 59 min |
| StyleGAN-lite + perceptual (λ=1.0) | 1.0 | **68.25** | 3.39 M | 25 | 87 min |
| StyleGAN-lite + perceptual (λ=1.0) | 0.7 | 77.01 | 3.39 M | 25 | 87 min |
| StyleGAN-lite + perceptual (λ=1.0) | 0.5 | 90.28 | 3.39 M | 25 | 87 min |

**Main observations**
- The perceptual loss reduces the FID of StyleGAN-lite from 119.4 to 68.3 (−43%).
- Lower truncation ψ increases FID for both StyleGAN-lite variants: samples become more typical but less diverse, which FID penalises.
- With the same discriminator and DCGAN hyperparameters, the DCGAN baseline obtains the lowest FID. StyleGAN-lite lacks several stabilisation techniques of the full StyleGAN (equalized learning rate, R1 regularisation, progressive growing, style-mixing regularisation), and the shared hyperparameters were tuned for DCGAN.

| Truncation trick | Fidelity–diversity trade-off |
|---|---|
| ![Truncation](figures/fig_truncation_StyleGAN-lite__perceptual_lambda1.0.png) | ![FID vs psi](figures/fig_fid_vs_psi.png) |

![Interpolation](figures/fig_interpolation.png)
![Style mixing](figures/fig_style_mixing.png)

All figures and the result table (`results_full.csv`, `results_full.md`) are in [`figures/`](figures/).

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
python app.py          # loads stylegan_lite_G.pt from this folder
```

## Repository structure

```
anime_stylegan_lite.ipynb   complete experiment (training, evaluation, figures, UI)
models.py                   DCGAN, StyleGAN-lite, discriminator, perceptual loss
app.py                      Gradio latent-space explorer
requirements.txt            dependencies for app.py
stylegan_lite_G.pt          trained generator weights (StyleGAN-lite + perceptual loss)
figures/                    figures and result tables
```

## Dataset

Anime Face Dataset: 63,565 cropped anime faces, collected by Brian Chao ([bchao1/Anime-Face-Dataset](https://github.com/bchao1/Anime-Face-Dataset)), downloaded from its Kaggle mirror: https://www.kaggle.com/datasets/splcher/animefacedataset

The project description also suggests the Anime Face Dataset by Soumik Rakshit (https://www.kaggle.com/datasets/soumikrakshit/anime-face-dataset); this project uses Chao's collection instead.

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
- Bhatia, M. (2022). Generating Anime Faces with GANs. *MLearning.ai* (Medium). https://medium.com/mlearning-ai/generating-anime-faces-with-gans-48679f2913e1
- Abid, A. et al. (2019). Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild. *arXiv:1906.02569*.

## Acknowledgements

- The project starts from the tutorial "Generating Anime Faces with GANs" (M. Bhatia, 2022, MLearning.ai on Medium); the DCGAN baseline follows the official PyTorch DCGAN example.
