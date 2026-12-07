"""
Models for the Darcy flow operator-learning study.

  * FNO2d : Fourier Neural Operator (Li et al., 2021), written to follow the
            architecture of the authors' original `fourier_2d.py` Darcy script
            (lift P -> 4 Fourier layers -> projection Q).
  * CNN2d : plain convolutional encoder-decoder baseline (no skip connections),
            sized to roughly match FNO's parameter count.

Both models take the same input: the permeability a(x) plus the (x, y) grid
coordinates as 3 channels, and output u(x) on the same grid.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
#  Fourier Neural Operator
# --------------------------------------------------------------------------- #
class SpectralConv2d(nn.Module):
    """Fourier integral operator  (K v)(x) = F^{-1}( R_phi . (F v) )(x).

    Only the lowest `modes1 x modes2` frequencies are kept. Because the input is
    real, rfft2 stores only k2 >= 0; we therefore need two weight blocks for the
    k1 >= 0 (top) and k1 < 0 (bottom) corners of the spectrum.
    """

    def __init__(self, in_ch, out_ch, modes1, modes2):
        super().__init__()
        self.modes1, self.modes2 = modes1, modes2
        scale = 1.0 / (in_ch * out_ch)
        self.w1 = nn.Parameter(scale * torch.rand(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.rand(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))

    @staticmethod
    def compl_mul2d(x, w):
        # (b, i, kx, ky), (i, o, kx, ky) -> (b, o, kx, ky)
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x):
        b, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(b, self.w1.shape[1], h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1, m2 = self.modes1, self.modes2
        out_ft[:, :, :m1, :m2] = self.compl_mul2d(x_ft[:, :, :m1, :m2], self.w1)
        out_ft[:, :, -m1:, :m2] = self.compl_mul2d(x_ft[:, :, -m1:, :m2], self.w2)
        return torch.fft.irfft2(out_ft, s=(h, w))


class FNO2d(nn.Module):
    """v_0 = P(a, x, y);  v_{t+1} = sigma( W v_t + K v_t );  u = Q(v_T)."""

    def __init__(self, modes=12, width=32, n_layers=4, padding=9, in_ch=3, physical_pad=False):
        super().__init__()
        self.padding = padding  # zero-pad: the Darcy problem is not periodic
        # physical_pad=True keeps the padded FFT period a fixed PHYSICAL length,
        # (61 + 9) / 60 = 7/6 of the domain (identical to padding=9 at s=61), instead
        # of a fixed number of pixels. With a fixed pixel pad the FFT period, and so
        # the physical meaning of every Fourier mode, changes with s.
        self.physical_pad = physical_pad
        self.lift = nn.Linear(in_ch, width)                                     # P
        self.spectral = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.pointwise = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])  # W
        self.proj1 = nn.Linear(width, 128)                                       # Q
        self.proj2 = nn.Linear(128, 1)

    def pad_for(self, s):
        if not self.physical_pad:
            return self.padding
        return round(7 * (s - 1) / 6) - s       # 4, 9, 19, 39 for s = 31, 61, 121, 241

    def forward(self, x):                       # x: (b, s, s, 3)
        pad = self.pad_for(x.shape[1])
        x = self.lift(x).permute(0, 3, 1, 2)    # (b, width, s, s)
        if pad:
            x = F.pad(x, [0, pad, 0, pad])
        n = len(self.spectral)
        for i, (K, W) in enumerate(zip(self.spectral, self.pointwise)):
            x = K(x) + W(x)
            if i < n - 1:
                x = F.gelu(x)
        if pad:
            x = x[..., :-pad, :-pad]
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.proj1(x))
        return self.proj2(x).squeeze(-1)        # (b, s, s)


# --------------------------------------------------------------------------- #
#  CNN baseline: convolutional encoder-decoder (no skip connections)
# --------------------------------------------------------------------------- #
def conv_gn(cin, cout, stride=1, groups=8):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1),
                         nn.GroupNorm(groups, cout), nn.GELU())


def deconv_gn(cin, cout, groups=8):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1),
                         nn.GroupNorm(groups, cout), nn.GELU())


class CNN2d(nn.Module):
    """Plain fully-convolutional encoder-decoder (image-to-image regression).

    Encoder: 3x3 convs with stride-2 downsampling  s -> s/2 -> s/4 -> s/8.
    Decoder: stride-2 transposed convs back to s.  No skip connections, so all
    information passes through the coarse s/8 bottleneck (as in the FCN /
    encoder-decoder baselines of Zhu & Zabaras 2018 used for comparison in the
    FNO paper). Inputs are padded to a multiple of 8 and cropped back.
    """

    def __init__(self, base=32, in_ch=3):
        super().__init__()
        c = [base, 2 * base, 4 * base, 8 * base]
        self.encoder = nn.Sequential(
            conv_gn(in_ch, c[0]), conv_gn(c[0], c[0]),
            conv_gn(c[0], c[1], stride=2), conv_gn(c[1], c[1]),
            conv_gn(c[1], c[2], stride=2), conv_gn(c[2], c[2]),
            conv_gn(c[2], c[3], stride=2), conv_gn(c[3], c[3]),
        )
        self.decoder = nn.Sequential(
            deconv_gn(c[3], c[2]), conv_gn(c[2], c[2]),
            deconv_gn(c[2], c[1]), conv_gn(c[1], c[1]),
            deconv_gn(c[1], c[0]), conv_gn(c[0], c[0]),
            nn.Conv2d(c[0], 1, 1),
        )

    def forward(self, x):                       # x: (b, s, s, 3)
        x = x.permute(0, 3, 1, 2)
        s = x.shape[-1]
        pad = (-s) % 8
        x = F.pad(x, [0, pad, 0, pad])
        out = self.decoder(self.encoder(x))[:, 0]
        return out[:, :s, :s]


def count_params(model):
    n = 0
    for p in model.parameters():
        n += p.numel() * (2 if p.is_complex() else 1)  # complex weight = 2 real numbers
    return n


def build(name, **kw):
    if name == "fno":
        return FNO2d(**kw)
    if name == "cnn":
        return CNN2d(**kw)
    raise ValueError(name)
