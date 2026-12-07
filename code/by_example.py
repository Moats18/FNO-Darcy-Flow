"""
CNN vs. FNO by example: a 7-layer FNO and a 7-layer CNN run on s = 64 and
s = 256 with the SAME weights. For every layer we print

  * the weight tensor shape (fixed: it does not depend on s),
  * the activation shape at s = 64 and at s = 256,
  * the receptive field of the centre pixel after that layer, as a fraction
    of the domain width (measured by back-propagation, as in receptive_field.py).

The FNO's padding is switched off so that the shapes are easy to read.

    python by_example.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import SpectralConv2d, count_params

W, M = 32, 12          # FNO width and modes per dimension


class FNO7(nn.Module):
    """Lift P, 7 Fourier layers, projection Q."""
    def __init__(self):
        super().__init__()
        self.lift = nn.Linear(3, W)
        self.K = nn.ModuleList([SpectralConv2d(W, W, M, M) for _ in range(7)])
        self.W = nn.ModuleList([nn.Conv2d(W, W, 1) for _ in range(7)])
        self.proj = nn.Linear(W, 1)

    def stages(self, x):                         # x: (1, 3, s, s)
        x = self.lift(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        out = []
        for i in range(7):
            x = self.K[i](x) + self.W[i](x)
            x = F.gelu(x) if i < 6 else x
            out.append(x)
        return out


def conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GELU())


def deconv(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.GELU())


class CNN7(nn.Module):
    """7-layer encoder-decoder: s -> s/2 -> s/4 -> s/4 -> s/2 -> s -> s."""
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            conv(3, 32), conv(32, 64, 2), conv(64, 128, 2), conv(128, 128),
            deconv(128, 64), deconv(64, 32), nn.Conv2d(32, 1, 1)])

    def stages(self, x):
        out = []
        for m in self.layers:
            x = m(x)
            out.append(x)
        return out


def rf_pixels(model, s, layer):
    """Width (input pixels) of the region seen by the centre pixel of `layer`."""
    x = torch.randn(1, 3, s, s, requires_grad=True)
    y = model.stages(x)[layer]
    h = y.shape[-1]
    y[0, :, h // 2, h // 2].sum().backward()
    rows = (x.grad[0].abs().sum(0) > 0).any(1).nonzero().flatten()
    return (rows.max() - rows.min() + 1).item()


if __name__ == "__main__":
    torch.manual_seed(0)
    fno, cnn = FNO7(), CNN7()
    fno_w = [(K.w1.shape, count_params(K) + count_params(Wl)) for K, Wl in zip(fno.K, fno.W)]
    cnn_w = [((m[0] if isinstance(m, nn.Sequential) else m).weight.shape, count_params(m)) for m in cnn.layers]
    for name, model, weights in (("FNO7", fno, fno_w), ("CNN7", cnn, cnn_w)):
        print(f"\n{name}  ({count_params(model):,} parameters)")
        with torch.no_grad():
            a = [tuple(t.shape) for t in model.stages(torch.randn(1, 3, 64, 64))]
            b = [tuple(t.shape) for t in model.stages(torch.randn(1, 3, 256, 256))]
        for i, (w, p) in enumerate(weights):
            r64, r256 = rf_pixels(model, 64, i), rf_pixels(model, 256, i)
            print(f"  L{i + 1}  w={tuple(w)}  params={p:>8,}  s64:{a[i]}  s256:{b[i]}"
                  f"  RF64={r64}px ({r64 / 64:.2f})  RF256={r256}px ({r256 / 256:.2f})")
    for s in (64, 256):
        print(f"rfft2 at s={s}: {tuple(torch.fft.rfft2(torch.zeros(1, W, s, s)).shape)}; kept block 2x({M},{M})")
