"""Numeric checks behind two statements in the report.

1. How often does each speaker's "eight" contain an internal pause (at least
   3 frames, 37 ms, that are 25 dB below the clip's peak, with sound after it)?
2. Within lucas, are the "eight" clips with a pause the ones heard as "six"?
3. Across methods, is leftover speaker information related to new-voice accuracy?
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import SPEAKERS, load, split  # noqa: E402


def has_pause(logmel, drop_db=25, min_frames=3):
    energy = 10 * np.log10(np.exp(logmel).sum(0))
    loud = energy > energy.max() - drop_db
    on = np.flatnonzero(loud)
    inside = ~loud[on[0]: on[-1] + 1]
    run = best = 0
    for q in inside:
        run = run + 1 if q else 0
        best = max(best, run)
    return best >= min_frames


if __name__ == "__main__":
    d = load()
    out = {}
    for digit in (8, 6):
        out[digit] = {n: float(np.mean([has_pause(x.double().numpy()) for x in
                      d["x"][(d["speaker"] == k) & (d["digit"] == digit)]])) for k, n in enumerate(SPEAKERS)}
        print(digit, {k: round(v, 2) for k, v in out[digit].items()})
    h = SPEAKERS.index("lucas")
    ix = split(d, h)["test_unseen"]
    pause = np.array([has_pause(d["x"][i].double().numpy()) for i in ix])
    is8 = (d["digit"][ix] == 8).numpy()
    as6 = np.mean([np.array(json.loads((ROOT / "results/methods" / f"baseline_h{h}_s{s}.json").read_text())
                   ["unseen_pred"]) == 6 for s in range(3)], axis=0)
    out["lucas_8_as_6"] = dict(with_pause=float(as6[is8 & pause].mean()), n_pause=int((is8 & pause).sum()),
                               without_pause=float(as6[is8 & ~pause].mean()), n_no=int((is8 & ~pause).sum()))
    print(out["lucas_8_as_6"])
    T = json.loads((ROOT / "results" / "summary.json").read_text())["methods"]
    x, y = [t["probe_linear"] for t in T.values()], [t["unseen"] for t in T.values()]
    out["corr_probe_vs_new_voice"] = float(np.corrcoef(x, y)[0, 1])
    print("correlation", out["corr_probe_vs_new_voice"])
    (ROOT / "results" / "claims.json").write_text(json.dumps(out, indent=1))
