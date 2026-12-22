"""Turn results/*.json into every table and figure in the report.

    python scripts/analyze.py

The unit of analysis is the held-out SPEAKER (n = 6): seeds are averaged first,
because three seeds on one voice are not three independent voices.
"""
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import SPEAKERS, load, split  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
ORDER = ["baseline", "remember", "forget0.3", "forget1", "forget3", "uda1",
         "mask", "warp", "meannorm", "warp+meannorm", "warp+forget1"]
LABEL = {"baseline": "Baseline", "remember": "Remember speaker", "forget0.3": "Forget, 0.3",
         "forget1": "Forget, 1", "forget3": "Forget, 3", "uda1": "Forget, unlabeled target",
         "mask": "Masking", "warp": "Voice warp", "meannorm": "Mean norm.",
         "warp+meannorm": "Warp + mean norm.", "warp+forget1": "Warp + forget, 1"}
INK, BLUE, ORANGE, TEAL, GREY = "#222222", "#2a6fbb", "#d9722e", "#2b9a84", "#9a9a9a"
SPK_COL = ["#2a6fbb", "#d9722e", "#2b9a84", "#8e5bb5", "#c4485f", "#8a7a2b"]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.titlesize": 9.5})


def load_runs(suite):
    out = {}
    for f in sorted((ROOT / "results" / suite).glob("*.json")):
        name, h, s = f.stem.rsplit("_", 2)
        out.setdefault(name, {})[(int(h[1:]), int(s[1:]))] = json.loads(f.read_text())
    return out


def by_speaker(runs, key):
    """Seed-averaged value for each held-out speaker."""
    hs = sorted({h for h, _ in runs})
    return np.array([np.mean([r[key] for (h2, _), r in runs.items() if h2 == h]) for h in hs])


def sign_flip_p(d):
    """Exact two-sided sign-flip test on paired per-speaker differences."""
    flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float(np.mean(np.abs(flips @ d) >= abs(d.sum()) - 1e-9))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=170)
    plt.close(fig)


def mean_or_none(runs, key):
    v = [r.get(key) for r in runs.values()]
    return None if None in v else float(np.mean(v))


def summarize(M, order=ORDER, base=None):
    base = by_speaker((base or M)["baseline"], "test_unseen")
    out = {}
    for m in order:
        u, r = by_speaker(M[m], "test_unseen"), M[m]
        seeds = [np.mean([v["test_unseen"] for (_, s), v in r.items() if s == k]) for k in range(3)]
        out[m] = dict(
            n=len(r), seen=float(by_speaker(r, "test_seen").mean()), unseen=float(u.mean()),
            unseen_per_speaker=u.tolist(), worst=float(u.min()), seed_sd=float(np.std(seeds, ddof=1)),
            diff=float((u - base).mean()), improved=int((u > base).sum()), p=sign_flip_p(u - base),
            probe=float(by_speaker(r, "probe_acc").mean()),
            probe_linear=float(by_speaker(r, "probe_linear_acc").mean()),
            adversary=mean_or_none(r, "adversary_acc"),
            adversary_eval=mean_or_none(r, "adversary_eval_acc"))
    return out


def fig_methods(T):
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    y = np.arange(len(ORDER))[::-1]
    for yy, m in zip(y, ORDER):
        t = T[m]
        ax.plot(t["seen"], yy, "|", color=GREY, ms=11, mew=2)
        for k, v in enumerate(t["unseen_per_speaker"]):
            ax.plot(v, yy + (k - 2.5) * .09, "o", ms=3.6, color=SPK_COL[k], alpha=.85)
        ax.plot(t["unseen"], yy, "D", ms=6, color=INK, zorder=5)
    ax.axvline(T["baseline"]["unseen"], color="#cccccc", lw=.9, ls=":")
    ax.set_yticks(y, [LABEL[m] for m in ORDER])
    ax.set(xlabel="digit accuracy", ylim=(-.6, len(ORDER) - .4))
    ax.plot([], [], "|", color=GREY, ms=10, mew=2, label="familiar voices")
    ax.plot([], [], "D", color=INK, ms=6, label="new voice (mean)")
    for k, n in enumerate(SPEAKERS):
        ax.plot([], [], "o", ms=4, color=SPK_COL[k], label=n)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, .5), fontsize=8)
    save(fig, "methods")


def fig_probe(T):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ms = ["baseline", "remember", "forget0.3", "forget1", "forget3"]
    x = np.arange(len(ms))
    ax = axs[0]
    ax.bar(x[1:] - .27, [T[m]["adversary"] for m in ms[1:]], .26, color=ORANGE, label="classifier used in training")
    ax.bar(x, [T[m]["probe_linear"] for m in ms], .26, color="#a9c6e6", label="fresh linear probe")
    ax.bar(x + .27, [T[m]["probe"] for m in ms], .26, color=BLUE, label="fresh MLP probe")
    ax.axhline(.2, color=INK, lw=.9, ls="--")
    ax.text(-.42, .225, "chance", fontsize=7.5)
    ax.set_xticks(x, ["Baseline", "Remember", "Forget\n0.3", "Forget\n1", "Forget\n3"], fontsize=7.5)
    ax.set(ylabel="speaker identification acc.", ylim=(0, 1.32), yticks=np.arange(0, 1.01, .2))
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    ax = axs[1]
    for m in ORDER:
        c = ORANGE if "forget" in m or m == "uda1" else (TEAL if m in ("mask", "warp", "meannorm", "warp+meannorm") else INK)
        ax.plot(T[m]["probe_linear"], T[m]["unseen"], "o", ms=5, color=c)
    for lab, c in (("no change / remember", INK), ("forget variants", ORANGE), ("augment / normalize", TEAL)):
        ax.plot([], [], "o", ms=5, color=c, label=lab)
    ax.set(xlabel="speaker info left (linear probe acc.)", ylabel="accuracy on new voice")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, "probe")


def fig_diversity(D):
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    ks, res = (1, 2, 4, 5), {}
    for m, c, lab in (("baseline", BLUE, "baseline"), ("warp", TEAL, "voice warp")):
        per = np.array([by_speaker(D[f"{m}-K{k}"], "test_unseen") for k in ks])
        seen = [by_speaker(D[f"{m}-K{k}"], "test_seen").mean() for k in ks]
        for j in range(6):
            ax.plot(ks, per[:, j], color=c, lw=.6, alpha=.3)
        ax.plot(ks, per.mean(1), "o-", color=c, lw=2, ms=5, label=f"{lab}, new voice")
        ax.plot(ks, seen, "o:", color=c, lw=1.2, ms=3, alpha=.8, label=f"{lab}, familiar voices")
        res[m] = dict(unseen=per.mean(1).tolist(), seen=[float(v) for v in seen], per_speaker=per.tolist())
    ax.set(xticks=ks, xlabel="training voices (400 clips in total)", ylabel="digit accuracy", ylim=(0, 1.02))
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, .5))
    save(fig, "diversity")
    return res


def confusion(runs, h=None):
    c = np.zeros((10, 10))
    for (hh, _), r in runs.items():
        if h is None or hh == h:
            np.add.at(c, (r["unseen_true"], r["unseen_pred"]), 1)
    return c / c.sum(1, keepdims=True)


def fig_failures(M, worst):
    """Confusions for the hardest new voice, and one confused pair as spectrograms."""
    c = confusion(M["baseline"], worst)
    off = c - np.diag(np.diag(c))
    a, b = np.unravel_index(off.argmax(), off.shape)
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.15), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1]))
    axs[0].imshow(c, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if c[i, j] >= .1:
                axs[0].text(j, i, f"{100 * c[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                            color="white" if c[i, j] > .55 else INK)
    axs[0].set(xticks=range(10), yticks=range(10), xlabel="predicted", ylabel="spoken",
               title=f"New voice: {SPEAKERS[worst]} (%)")
    axs[0].tick_params(labelsize=7)
    d = load()
    other = (worst + 1) % 6
    ix = split(d, worst)["test_unseen"]
    r = M["baseline"][(worst, 0)]
    wrong = [i for i, t, p in zip(ix.tolist(), r["unseen_true"], r["unseen_pred"]) if t == a and p == b]
    pick = lambda s, g: ((d["speaker"] == s) & (d["digit"] == g)).nonzero()[0, 0].item()
    ex = [(wrong[0] if wrong else pick(worst, a), f"{SPEAKERS[worst]} says {a}\n(heard as {b})"),
          (pick(other, a), f"{SPEAKERS[other]} says {a}"), (pick(other, b), f"{SPEAKERS[other]} says {b}")]
    for ax, (i, t) in zip(axs[1:], ex):
        im = d["x"][i].numpy()
        ax.imshow(im, origin="lower", aspect="auto", cmap="magma", vmin=np.percentile(im, 99.5) - 12, vmax=im.max())
        ax.set(xticks=[], yticks=[], title=t, xlabel="time")
        for s in ax.spines.values():
            s.set_visible(False)
    axs[1].set_ylabel("mel frequency")
    fig.tight_layout(w_pad=.6)
    save(fig, "failures")
    top = sorted(((off[i, j], int(i), int(j)) for i in range(10) for j in range(10)), reverse=True)[:5]
    return dict(speaker=SPEAKERS[worst], top_confusions=[(round(float(v), 3), i, j) for v, i, j in top])


def main():
    M, D = load_runs("methods"), load_runs("diversity")
    T = summarize(M)
    print(f"{'method':15s} n  familiar  new   worst  diff   better  p     seedSD adv   linear mlp")
    for m, t in T.items():
        adv = f"{t['adversary']:.2f}" if t["adversary"] is not None else "  - "
        print(f"{m:15s} {t['n']:2d} {t['seen']:.3f}  {t['unseen']:.3f}  {t['worst']:.3f}  {t['diff']:+.3f}  "
              f"{t['improved']}/6  {t['p']:.3f}  {t['seed_sd']:.3f}  {adv}  {t['probe_linear']:.2f}  {t['probe']:.2f}  "
              + " ".join(f"{v:.2f}" for v in t["unseen_per_speaker"]))
    fig_methods(T); fig_probe(T)
    F = load_runs("followup")
    FT = summarize(F, list(F), base=M)
    print("\nfollow-up")
    for m, t in FT.items():
        print(f"{m:12s} {t['n']:2d} seen {t['seen']:.3f} new {t['unseen']:.3f} diff {t['diff']:+.3f} {t['improved']}/6 "
              f"p {t['p']:.3f} adv(train) {t['adversary']} adv(eval) {t['adversary_eval']} "
              f"linear {t['probe_linear']:.2f} mlp {t['probe']:.2f}")
    div = fig_diversity(D)
    print("diversity", json.dumps({m: dict(unseen=v["unseen"], seen=v["seen"]) for m, v in div.items()}))
    fail = fig_failures(M, int(np.argmin(T["baseline"]["unseen_per_speaker"])))
    print("failures", fail)
    (ROOT / "results" / "summary.json").write_text(
        json.dumps(dict(methods=T, followup=FT, diversity=div, failures=fail), indent=1))


if __name__ == "__main__":
    main()
