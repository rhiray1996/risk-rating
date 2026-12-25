"""Added after the first comparison: what if people review the most unusual customers and we train on their findings?"""

import json
import sys

import numpy as np
import pandas as pd

from . import haste, ibm
from .experiment import HIGH, OUT, SEEDS
from .rate import fit, score, top, unusual

SHARES = [0.02, 0.05, 0.10, 0.20]  # share of customers reviewed
WAYS = ["unusual", "random"]


def found(train, test, truth_train, truth_test, share: float, way: str, seed: int) -> np.ndarray:
    """Which risky test customers are rated high, after reviewing this share of the training customers."""
    rng = np.random.default_rng(seed)
    order = np.argsort(-unusual(train, seed), kind="stable") if way == "unusual" else rng.permutation(len(train))
    labels = np.zeros(len(train), dtype=int)  # customers nobody reviewed are treated as not risky
    reviewed = order[: round(share * len(train))]
    labels[reviewed] = truth_train[reviewed]
    if labels.sum() == 0:
        return np.full(int(truth_test.sum()), HIGH)  # nothing confirmed, so no better than chance
    s = score(fit(train, labels, seed), test) + rng.random(len(test)) * 1e-6
    return top(s, HIGH)[truth_test].astype(float)


def groups(name: str):
    """(train, test, train answers, test answers) for each separate model."""
    if name == "haste":
        data = {p: (*haste.load(p)[:2], haste.answers(p)) for p in haste.PLACES}
        for a, b in (haste.PLACES, haste.PLACES[::-1]):
            for kind in ("individual", "business"):
                (x, kx, y), (z, kz, w) = data[a], data[b]
                i, j = x.index[(kx == kind).to_numpy()], z.index[(kz == kind).to_numpy()]
                yield x.loc[i], z.loc[j], y.loc[i].to_numpy(), w.loc[j].to_numpy()
    else:
        x, kinds, truth = ibm.load()
        half = np.random.default_rng(7).random(len(x)) < 0.5
        for kind in ibm.KINDS:
            same = (kinds == kind).to_numpy()
            yield x[half & same], x[~half & same], truth[half & same].to_numpy(), truth[~half & same].to_numpy()


def main(name: str) -> dict:
    parts = list(groups(name))
    rng = np.random.default_rng(0)
    result = {}
    for way in WAYS:
        for share in SHARES:
            each = np.concatenate([np.mean([found(*p, share, way, s) for s in SEEDS], axis=0) for p in parts])
            means = [each[rng.integers(len(each), size=len(each))].mean() for _ in range(1000)]
            result[f"{way}-{share}"] = {"share": round(float(each.mean()), 4), "range": [round(float(q), 4) for q in np.percentile(means, [2.5, 97.5])]}
            print(name, way, share, result[f"{way}-{share}"], flush=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "review": result}, indent=1) + "\n")
    return result


if __name__ == "__main__":
    main(sys.argv[1])
