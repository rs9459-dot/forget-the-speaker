"""Run the experiment suites; each run is saved to results/<suite>/<name>.json.

    python scripts/run_experiments.py methods followup diversity --workers 2

Finished runs are skipped, so an interrupted suite can be restarted.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

METHODS = {
    "baseline": {},
    "remember": dict(adv=-1.0),
    "forget0.3": dict(adv=0.3),
    "forget1": dict(adv=1.0),
    "forget3": dict(adv=3.0),
    "uda1": dict(adv=1.0, uda=True),
    "mask": dict(mask=True),
    "warp": dict(warp=0.2),
    "meannorm": dict(mean_norm=True),
    "warp+meannorm": dict(warp=0.2, mean_norm=True),
    "warp+forget1": dict(warp=0.2, adv=1.0),
}


# Designed AFTER seeing the main comparison, to test two objections to it:
# was the adversary too weak, and was the voice warp too strong?
FOLLOWUP = {
    "forget1": dict(adv=1.0),  # repeated to record adversary_eval_acc
    "forget1x10": dict(adv=1.0, adv_steps=10),
    "forget3x10": dict(adv=3.0, adv_steps=10),
    "warp0.05": dict(warp=0.05),
    "warp0.1": dict(warp=0.1),
}


def suites():
    # Main comparison: every method on all 6 held-out speakers, 3 seeds.
    methods = {f"{m}_h{h}_s{s}": dict(held_out=h, seed=s, **kw)
               for s in range(3) for h in range(6) for m, kw in METHODS.items()}
    followup = {f"{m}_h{h}_s{s}": dict(held_out=h, seed=s, **kw)
                for s in range(3) for h in range(6) for m, kw in FOLLOWUP.items()}
    # Diversity: K training voices, always 400 training clips in total.
    diversity = {}
    for s in range(3):
        for h in range(6):
            others = [k for k in range(6) if k != h]
            rot = others[(s * 2) % 5:] + others[: (s * 2) % 5]  # which K voices varies by seed
            for k in (1, 2, 4, 5):
                for m in ("baseline", "warp"):
                    diversity[f"{m}-K{k}_h{h}_s{s}"] = dict(
                        held_out=h, seed=s, train_speakers=sorted(rot[:k]),
                        per_speaker=400 // k, **METHODS[m])
    return dict(methods=methods, followup=followup, diversity=diversity)


def job(path, kwargs):
    import torch
    torch.set_num_threads(1)
    from src.train import Config, train
    out = train(Config(**kwargs))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.rename(path)
    return f"{path.stem}: seen={out['test_seen']:.3f} unseen={out['test_unseen']:.3f} ({out['seconds']:.0f}s)"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suites", nargs="+", choices=["methods", "followup", "diversity"])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    from src.data import load
    load()  # download and cache features once, before starting workers
    todo = [(ROOT / "results" / n / f"{r}.json", kw)
            for n in args.suites for r, kw in suites()[n].items()]
    todo = [t for t in todo if not t[0].exists()]
    print(f"{len(todo)} runs to do", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        futures = [ex.submit(job, *t) for t in todo]
        for i, f in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(todo)}] {f.result()}", flush=True)


if __name__ == "__main__":
    main()
