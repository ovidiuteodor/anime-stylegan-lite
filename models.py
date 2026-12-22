import torch
import torch.nn as nn
import torch.nn.functional as F


def dcgan_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class DCGANGenerator(nn.Module):
    def __init__(self, z_dim=128, ch=64):
        super().__init__()
        self.z_dim = z_dim


        BN = lambda c: nn.BatchNorm2d(c, track_running_stats=False)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, ch * 8, 4, 1, 0, bias=False),
            BN(ch * 8), nn.ReLU(True),
            nn.ConvTranspose2d(ch * 8, ch * 4, 4, 2, 1, bias=False),
            BN(ch * 4), nn.ReLU(True),
            nn.ConvTranspose2d(ch * 4, ch * 2, 4, 2, 1, bias=False),
            BN(ch * 2), nn.ReLU(True),
            nn.ConvTranspose2d(ch * 2, ch, 4, 2, 1, bias=False),
            BN(ch), nn.ReLU(True),
            nn.ConvTranspose2d(ch, 3, 4, 2, 1, bias=False),
            nn.Tanh(),
        )
        self.apply(dcgan_init)

    def forward(self, z, psi=1.0):
        return self.net(z.view(z.size(0), -1, 1, 1))


class Discriminator(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ch, ch * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ch * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ch * 2, ch * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ch * 4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ch * 4, ch * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ch * 8), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ch * 8, 1, 4, 1, 0, bias=False),
        )
        self.apply(dcgan_init)

    def forward(self, x):
        return self.net(x).view(-1)


class PixelNorm(nn.Module):
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-8)


class MappingNetwork(nn.Module):
    def __init__(self, z_dim=128, w_dim=128, n_layers=4):
        super().__init__()
        layers = [PixelNorm()]
        for i in range(n_layers):
            layers += [nn.Linear(z_dim if i == 0 else w_dim, w_dim), nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(*layers)


        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                nn.init.zeros_(m.bias)

    def forward(self, z):
        return self.net(z)


class NoiseInjection(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        noise = torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device, dtype=x.dtype)
        return x + self.weight * noise


class AdaIN(nn.Module):
    def __init__(self, channels, w_dim):
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=False)
        self.style = nn.Linear(w_dim, channels * 2)

        nn.init.normal_(self.style.weight, 0.0, 1.0 / w_dim ** 0.5)
        nn.init.zeros_(self.style.bias)

    def forward(self, x, w):
        gamma, beta = self.style(w).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        return self.norm(x) * (1 + gamma) + beta


class StyleBlock(nn.Module):
    def __init__(self, in_ch, out_ch, w_dim, upsample=True):
        super().__init__()
        self.upsample = upsample
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1)
        self.noise1 = NoiseInjection(out_ch)
        self.adain1 = AdaIN(out_ch, w_dim)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.noise2 = NoiseInjection(out_ch)
        self.adain2 = AdaIN(out_ch, w_dim)
        self.act = nn.LeakyReLU(0.2, True)

    def forward(self, x, w1, w2):
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.adain1(self.act(self.noise1(self.conv1(x))), w1)
        x = self.adain2(self.act(self.noise2(self.conv2(x))), w2)
        return x


class StyleGANLiteGenerator(nn.Module):
    def __init__(self, z_dim=128, w_dim=128, channels=(256, 256, 128, 64, 32), n_mapping=4):
        super().__init__()
        self.z_dim, self.w_dim = z_dim, w_dim
        self.mapping = MappingNetwork(z_dim, w_dim, n_mapping)
        self.const = nn.Parameter(torch.randn(1, channels[0], 4, 4))
        blocks, in_ch = [], channels[0]
        for i, c in enumerate(channels):
            blocks.append(StyleBlock(in_ch, c, w_dim, upsample=(i > 0)))
            in_ch = c
        self.blocks = nn.ModuleList(blocks)
        self.to_rgb = nn.Conv2d(in_ch, 3, 1)
        self.num_ws = 2 * len(channels)

        self.register_buffer("w_avg", torch.zeros(w_dim))

    def synthesis(self, ws):
        if ws.dim() == 2:
            ws = ws.unsqueeze(1).expand(-1, self.num_ws, -1)
        x = self.const.expand(ws.size(0), -1, -1, -1)
        for i, block in enumerate(self.blocks):
            x = block(x, ws[:, 2 * i], ws[:, 2 * i + 1])
        return torch.tanh(self.to_rgb(x))

    def truncate(self, w, psi):
        return self.w_avg + psi * (w - self.w_avg)

    def forward(self, z, psi=1.0):
        w = self.mapping(z)
        if psi != 1.0:
            w = self.truncate(w, psi)
        return self.synthesis(w)

    @torch.no_grad()
    def compute_w_avg(self, n=10000, batch=1000):
        device = self.const.device
        total = torch.zeros(self.w_dim, device=device)
        for i in range(0, n, batch):
            z = torch.randn(min(batch, n - i), self.z_dim, device=device)
            total += self.mapping(z).sum(0)
        self.w_avg.copy_(total / n)
        return self.w_avg


class VGGFeatures(nn.Module):
    def __init__(self, layer_idx=16, pretrained=True):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vgg = vgg16(weights=weights).features[:layer_idx].eval()
        for p in self.vgg.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = ((x + 1) / 2 - self.mean) / self.std
        return self.vgg(x)


def perceptual_stat_loss(feat_fake, feat_real):
    mu_fake = feat_fake.mean(dim=0)
    mu_real = feat_real.mean(dim=0).detach()
    return F.mse_loss(mu_fake, mu_real) / (mu_real.pow(2).mean() + 1e-8)
