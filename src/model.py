"""Small CNN encoder, classification heads and the gradient-reversal layer."""
import torch
import torch.nn as nn


class GradReverse(torch.autograd.Function):
    """Identity in the forward pass; multiplies gradients by -lam going back."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class Encoder(nn.Module):
    """Log-mel image [B, 40, 64] -> 64-dimensional feature vector."""

    def __init__(self, width=16, dim=64):
        super().__init__()
        layers, c = [], 1
        for w, k in ((width, 5), (2 * width, 3), (4 * width, 3)):
            layers += [nn.Conv2d(c, w, k, stride=2, padding=k // 2, bias=False),
                       nn.BatchNorm2d(w), nn.ReLU()]
            c = w
        self.conv = nn.Sequential(*layers)
        # Keep coarse frequency (5 bins) and time (4 bins) position.
        self.pool = nn.AvgPool2d((1, 2))
        self.proj = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(c * 5 * 4, dim), nn.ReLU())

    def forward(self, x):
        return self.proj(self.pool(self.conv(x[:, None])))


def mlp_head(dim, n_out, hidden=64):
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, n_out))
