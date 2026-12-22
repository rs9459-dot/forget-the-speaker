"""Train one recogniser on one leave-one-speaker-out fold and evaluate it.

Methods (a config is a combination of the options below)
  baseline      digit cross-entropy only
  adv > 0       a speaker classifier reads the features through gradient
                reversal, pushing the encoder to erase speaker identity
                (DANN, Ganin et al. 2016)
  adv < 0       same network, gradient NOT reversed: ordinary multi-task
                learning that pushes the encoder to keep speaker identity
  adv_steps     gives the adversary extra updates on frozen features, so that
                it stays strong and the encoder cannot simply outrun it
  uda           the adversary also sees unlabelled clips of the new speaker
                and separates "training speakers" from "new speaker", which
                is the original domain-adaptation form of DANN
  warp / mask   augmentation, see augment.py
  mean_norm     subtract each clip's average spectrum (channel removal)
"""
import math
import time
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .augment import freq_warp, mask
from .data import SPEAKERS, load, split
from .model import Encoder, GradReverse, mlp_head


@dataclass
class Config:
    held_out: int = 0
    seed: int = 0
    adv: float = 0.0
    adv_steps: int = 0  # extra adversary-only updates per training step
    uda: bool = False
    warp: float = 0.0
    mask: bool = False
    mean_norm: bool = False
    train_speakers: Optional[list] = None
    per_speaker: Optional[int] = None
    steps: int = 800
    batch: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-2


def prepare(x, train_idx, mean_norm):
    if mean_norm:
        x = x - x.mean(2, keepdim=True)
    mu, sd = x[train_idx].mean(), x[train_idx].std()
    return (x - mu) / sd


@torch.no_grad()
def features(enc, x):
    enc.eval()
    return torch.cat([enc(b) for b in x.split(500)])


def speaker_probe(z_tr, s_tr, z_te, s_te, seed, linear=False, steps=400):
    """Accuracy of a NEW classifier trained to read the speaker from frozen features."""
    torch.manual_seed(seed + 77)
    mu, sd = z_tr.mean(0), z_tr.std(0) + 1e-5
    z_tr, z_te = (z_tr - mu) / sd, (z_te - mu) / sd
    n_out = int(s_tr.max()) + 1
    net = nn.Linear(z_tr.shape[1], n_out) if linear else mlp_head(z_tr.shape[1], n_out)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    for _ in range(steps):
        j = torch.randint(len(z_tr), (128,))
        loss = F.cross_entropy(net(z_tr[j]), s_tr[j])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (net(z_te).argmax(1) == s_te).float().mean().item()


def train(cfg: Config, return_model=False):
    t0 = time.time()
    torch.set_flush_denormal(True)
    torch.set_num_threads(1)  # needed for exact repeats: thread count changes rounding
    data = load()
    ix = split(data, cfg.held_out, cfg.train_speakers, cfg.per_speaker, cfg.seed)
    x = prepare(data["x"], ix["train"], cfg.mean_norm)
    y = data["digit"]
    # Relabel training speakers 0..K-1 for the adversary and the probe.
    spk_ids = sorted(set(data["speaker"][ix["train"]].tolist()))
    remap = torch.full((len(SPEAKERS),), -1)
    remap[spk_ids] = torch.arange(len(spk_ids))
    s = remap[data["speaker"]]

    torch.manual_seed(cfg.seed)
    enc = Encoder()
    head = nn.Linear(64, 10)
    adv = mlp_head(64, 2 if cfg.uda else len(spk_ids))
    params = [*enc.parameters(), *head.parameters(), *adv.parameters()]
    opt = torch.optim.AdamW(params, cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.steps)
    adv_opt = torch.optim.AdamW(adv.parameters(), cfg.lr, weight_decay=cfg.weight_decay)
    g = torch.Generator().manual_seed(1000 + cfg.seed)

    def augment(b):
        if cfg.warp:
            b = freq_warp(b, cfg.warp, cfg.warp / 2)
        return mask(b) if cfg.mask else b

    hist, adv_acc = {"step": [], "val": [], "unseen": [], "adv_acc": []}, 0.0
    for step in range(1, cfg.steps + 1):
        enc.train()
        j = ix["train"][torch.randint(len(ix["train"]), (cfg.batch,), generator=g)]
        xb = augment(x[j])
        if cfg.uda:  # half-size batch of unlabelled clips from the new speaker
            k = ix["adapt"][torch.randint(len(ix["adapt"]), (cfg.batch // 2,), generator=g)]
            z = enc(torch.cat([xb, augment(x[k])]))
            dom = torch.cat([torch.zeros(cfg.batch), torch.ones(cfg.batch // 2)]).long()
        else:
            z, dom = enc(xb), s[j]
        loss = F.cross_entropy(head(z[: cfg.batch]), y[j])
        if cfg.adv and cfg.adv_steps:
            zd = z.detach()
            for _ in range(cfg.adv_steps):
                a_loss = F.cross_entropy(adv(zd), dom)
                adv_opt.zero_grad(); a_loss.backward(); adv_opt.step()
        if cfg.adv:
            # Schedule of Ganin et al.: ramp the reversed gradient from 0 to adv.
            lam = cfg.adv * (2 / (1 + math.exp(-10 * step / cfg.steps)) - 1)
            out = adv(GradReverse.apply(z, lam))
            loss = loss + F.cross_entropy(out, dom)
            adv_acc = 0.95 * adv_acc + 0.05 * (out.argmax(1) == dom).float().mean().item()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0:
            hist["step"].append(step)
            hist["adv_acc"].append(adv_acc)
            for name, key in (("val", "val"), ("unseen", "test_unseen")):
                p = head(features(enc, x[ix[key]])).argmax(1)
                hist[name].append((p == y[ix[key]]).float().mean().item())

    z = {k: features(enc, x[ix[k]]) for k in ix}
    pred = {k: head(z[k]).argmax(1) for k in ix}
    acc = lambda k: (pred[k] == y[ix[k]]).float().mean().item()
    probe = lambda linear: None if len(spk_ids) < 2 else speaker_probe(
        z["train"], s[ix["train"]], z["test_seen"], s[ix["test_seen"]], cfg.seed, linear)
    out = dict(
        config=asdict(cfg), n_train=len(ix["train"]),
        val=acc("val"), test_seen=acc("test_seen"), test_unseen=acc("test_unseen"),
        adversary_acc=adv_acc if cfg.adv else None,
        # Same clips and same (evaluation) mode as the probes, for a fair comparison.
        adversary_eval_acc=(adv(z["test_seen"]).argmax(1) == s[ix["test_seen"]]).float().mean().item()
        if cfg.adv and not cfg.uda else None,
        probe_acc=probe(False), probe_linear_acc=probe(True),
        unseen_true=y[ix["test_unseen"]].tolist(), unseen_pred=pred["test_unseen"].tolist(),
        history=hist, seconds=time.time() - t0)
    return (out, enc, head, x, ix) if return_model else out
