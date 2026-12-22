"""Free Spoken Digit Dataset: download, log-mel features and speaker splits."""
import subprocess
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FSDD_URL = "https://github.com/Jakobovski/free-spoken-digit-dataset.git"
FSDD_COMMIT = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
SPEAKERS = ["george", "jackson", "lucas", "nicolas", "theo", "yweweler"]
SR, N_FFT, HOP, N_MELS, FRAMES = 8000, 256, 100, 40, 64  # 64 frames = 0.8 s


def mel_filterbank():
    """Triangular filters equally spaced on the mel scale, [n_mels, n_bins]."""
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = inv(np.linspace(mel(60), mel(SR / 2), N_MELS + 2))
    bins = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    up = (bins - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - bins) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down))


def log_mel(wave, fb):
    """Peak-normalised waveform -> log-mel image [n_mels, FRAMES], centred in time."""
    wave = wave.astype(np.float64)
    wave = wave / (np.abs(wave).max() + 1e-9)
    if len(wave) < N_FFT:
        wave = np.pad(wave, (0, N_FFT - len(wave)))
    _, _, z = stft(wave, SR, nperseg=N_FFT, noverlap=N_FFT - HOP, padded=False)
    m = np.log(fb @ (np.abs(z) ** 2) + 1e-8)
    t = m.shape[1]
    if t >= FRAMES:
        s = (t - FRAMES) // 2
        return m[:, s : s + FRAMES]
    out = np.full((N_MELS, FRAMES), np.log(1e-8))
    s = (FRAMES - t) // 2
    out[:, s : s + t] = m
    return out


def load():
    """Return dict of tensors x [3000, 40, 64], digit, speaker, index."""
    cache = DATA / "features.pt"
    if cache.exists():
        return torch.load(cache)
    repo = DATA / "fsdd"
    if not repo.exists():
        DATA.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", "-q", FSDD_URL, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "-q", FSDD_COMMIT], check=True)
    fb, rows = mel_filterbank(), []
    for f in sorted((repo / "recordings").glob("*.wav")):
        digit, speaker, idx = f.stem.split("_")
        sr, wave = wavfile.read(f)
        assert sr == SR
        if wave.ndim > 1:
            wave = wave.mean(1)
        rows.append((log_mel(wave, fb), int(digit), SPEAKERS.index(speaker), int(idx)))
    x, d, s, i = zip(*rows)
    out = dict(x=torch.tensor(np.stack(x), dtype=torch.float32),
               digit=torch.tensor(d), speaker=torch.tensor(s), index=torch.tensor(i))
    torch.save(out, cache)
    return out


def split(data, held_out, train_speakers=None, per_speaker=None, seed=0):
    """Index sets for one leave-one-speaker-out fold.

    Training speakers:  recordings 0-4 test_seen, 5-9 val, 10-49 train
    Held-out speaker:   recordings 0-24 test_unseen, 25-49 adapt
    `adapt` clips are used, without labels, only by the "dann_uda" method.
    per_speaker limits training clips per speaker (balanced over digits).
    """
    s, i = data["speaker"], data["index"]
    others = [k for k in range(len(SPEAKERS)) if k != held_out]
    tr_spk = others if train_speakers is None else train_speakers
    assert held_out not in tr_spk
    known = torch.isin(s, torch.tensor(tr_spk))
    train = (known & (i >= 10)).nonzero()[:, 0]
    if per_speaker is not None:
        g = torch.Generator().manual_seed(seed)
        keep = []
        for k in tr_spk:
            for d in range(10):
                c = train[(s[train] == k) & (data["digit"][train] == d)]
                keep.append(c[torch.randperm(len(c), generator=g)[: per_speaker // 10]])
        train = torch.cat(keep)
    return dict(
        train=train,
        val=(known & (i >= 5) & (i < 10)).nonzero()[:, 0],
        test_seen=(known & (i < 5)).nonzero()[:, 0],
        test_unseen=((s == held_out) & (i < 25)).nonzero()[:, 0],
        adapt=((s == held_out) & (i >= 25)).nonzero()[:, 0],
    )
