"""Augmentations on log-mel batches [B, mels, frames]."""
import torch
import torch.nn.functional as F


def freq_warp(x, strength=0.2, max_shift=0.1):
    """Imitate a different voice by stretching and shifting the frequency axis.

    A simplified form of vocal tract length perturbation (Jaitly & Hinton 2013):
    one random stretch in [1-strength, 1+strength] and one shift per clip.
    """
    b = x.shape[0]
    scale = 1 + strength * (2 * torch.rand(b) - 1)
    shift = 2 * max_shift * (2 * torch.rand(b) - 1)  # in grid units (range 2)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = 1
    theta[:, 1, 1] = scale
    theta[:, 1, 2] = shift
    grid = F.affine_grid(theta, (b, 1, *x.shape[1:]), align_corners=False)
    return F.grid_sample(x[:, None], grid, padding_mode="border", align_corners=False)[:, 0]


def mask(x, max_f=10, max_t=16):
    """SpecAugment-style masking: one frequency band and one time band per clip.

    A control: it regularises equally hard but does not imitate a new voice.
    """
    b, nf, nt = x.shape
    fill = x.mean((1, 2), keepdim=True)
    f, t = torch.arange(nf)[None], torch.arange(nt)[None]

    def band(n, width, pos):
        w = (torch.rand(b, 1) * (width + 1)).floor()
        start = (torch.rand(b, 1) * (n - w + 1)).floor()
        return (pos >= start) & (pos < start + w)

    m = band(nf, max_f, f)[:, :, None] | band(nt, max_t, t)[:, None, :]
    return torch.where(m, fill, x)
