"""Fast sanity checks:  python -m pytest -q"""
import torch

from src.augment import freq_warp, mask
from src.data import load, split
from src.model import Encoder, GradReverse


def test_folds_never_leak():
    d = load()
    for h in range(6):
        ix = split(d, h)
        allidx = torch.cat(list(ix.values()))
        assert len(allidx.unique()) == len(allidx) == 3000
        for k in ("train", "val", "test_seen"):
            assert not (d["speaker"][ix[k]] == h).any()
        assert (d["speaker"][ix["test_unseen"]] == h).all()


def test_subsampled_training_sets_have_equal_size_and_balance():
    d = load()
    for spk in ([1], [1, 2], [1, 2, 3, 4], [1, 2, 3, 4, 5]):
        tr = split(d, 0, spk, 400 // len(spk), seed=1)["train"]
        assert len(tr) == 400
        assert (d["digit"][tr].bincount() == 40).all()


def test_gradient_reversal():
    x = torch.randn(3, requires_grad=True)
    y = GradReverse.apply(x, 2.0)
    assert torch.equal(x, y)
    y.sum().backward()
    assert torch.equal(x.grad, torch.full((3,), -2.0))


def test_augmentations():
    x = torch.randn(8, 40, 64)
    assert freq_warp(x).shape == mask(x).shape == x.shape
    assert torch.allclose(freq_warp(x, 0.0, 0.0), x, atol=1e-5)
    # Warping moves energy along frequency but never along time.
    y = torch.zeros(4, 40, 64)
    y[:, :, 30] = 1
    w = freq_warp(y)
    assert w[:, :, :30].abs().max() < 1e-4 and w[:, :, 31:].abs().max() < 1e-4


def test_encoder_shape():
    assert Encoder()(torch.randn(2, 40, 64)).shape == (2, 64)
