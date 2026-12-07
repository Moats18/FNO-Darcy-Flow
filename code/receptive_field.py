"""
Layer-by-layer breakdown of FNO2d vs CNN2d, and a receptive-field measurement.

  * prints the output shape and parameter count of every stage of both models
    for an s = 61 input;
  * measures how much of the input domain one output pixel can "see", by
    back-propagating from the centre output pixel and measuring the extent of
    the non-zero input gradient, at s = 61, 121, 241 with the SAME weights.

GroupNorm is replaced by Identity for the receptive-field test only: its
mean/variance statistics are taken over every pixel, which would make the
gradient formally non-zero everywhere even though GroupNorm only rescales.

    python receptive_field.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import FNO2d, CNN2d, count_params


def breakdown(s=61):
    x = torch.randn(1, s, s, 3)
    fno, cnn = FNO2d(), CNN2d()

    print(f"FNO2d  ({count_params(fno):,} parameters)")
    h = fno.lift(x)
    print(f"  lift P        {tuple(h.shape)}  {count_params(fno.lift):>9,}")
    h = F.pad(h.permute(0, 3, 1, 2), [0, fno.padding, 0, fno.padding])
    print(f"  permute+pad   {tuple(h.shape)}")
    print(f"  rfft2         {tuple(torch.fft.rfft2(h).shape)} (complex)")
    for i, (K, W) in enumerate(zip(fno.spectral, fno.pointwise)):
        h = K(h) + W(h)
        print(f"  Fourier {i + 1}     {tuple(h.shape)}  {count_params(K) + count_params(W):>9,}")

    print(f"\nCNN2d  ({count_params(cnn):,} parameters)")
    h = F.pad(x.permute(0, 3, 1, 2), [0, (-s) % 8, 0, (-s) % 8])
    print(f"  permute+pad   {tuple(h.shape)}")
    for part in ("encoder", "decoder"):
        for i, m in enumerate(getattr(cnn, part)):
            h = m(h)
            print(f"  {part[:3]} {i}         {tuple(h.shape)}  {count_params(m):>9,}")


def strip_groupnorm(m):
    for name, child in m.named_children():
        if isinstance(child, nn.GroupNorm):
            setattr(m, name, nn.Identity())
        else:
            strip_groupnorm(child)


def receptive_field(model, s):
    """Width (pixels) of the input region that affects the centre output pixel."""
    x = torch.randn(1, s, s, 3, requires_grad=True)
    model(x)[0, s // 2, s // 2].backward()
    hit = x.grad[0].abs().sum(-1) > 0
    rows = hit.any(1).nonzero().flatten()
    return (rows.max() - rows.min() + 1).item()


if __name__ == "__main__":
    torch.manual_seed(0)
    breakdown()
    cnn, fno = CNN2d(), FNO2d()
    strip_groupnorm(cnn)
    print("\n   s   CNN RF (px)   CNN frac   FNO RF (px)   FNO frac")
    for s in (61, 121, 241):
        rc, rf = receptive_field(cnn, s), receptive_field(fno, s)
        print(f"{s:4d}   {rc:11d}   {rc / s:8.2f}   {rf:11d}   {rf / s:8.2f}")
