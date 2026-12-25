"""Compare ways of making starting labels. The hidden answer is used only to score them."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import haste, ibm
from .rate import FLAGGED, fit, score, sign_count, starting_labels, top, unusual

OUT = Path(__file__).parents[1] / "results"
HIGH = 0.10  # the riskiest 10% of each kind of customer are rated high
SEEDS = range(5)
METHODS = ["unusual", "signs", "both"]


def rate(train: pd.DataFrame, test: pd.DataFrame, signs, truth: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Scores for the test customers from every method. Only "informed" may see the answer, as an upper limit."""
    jitter = np.random.default_rng(seed).random(len(test)) * 1e-6  # breaks ties at random
    out = {"unusual_alone": unusual(test, seed), "signs_alone": sign_count(test, signs) + jitter}
    labels = starting_labels(train, signs, seed)
    for name in METHODS:
        out[name] = score(fit(train, labels[name], seed), test) + jitter
    out["informed"] = score(fit(train, truth.astype(int), seed), test) + jitter
    return out


def rows_haste() -> tuple[list[pd.DataFrame], int]:
    """Build on one institution, rate the customers of the other. Then swap."""
    data = {p: haste.load(p) for p in haste.PLACES}
    rows = []
    for a, b in (haste.PLACES, haste.PLACES[::-1]):
        (x, kind_x, _), (z, kind_z, who) = data[a], data[b]
        for kind in ("individual", "business"):
            i, j = kind_x == kind, kind_z == kind
            y = haste.answers(a).reindex(x.index[i]).to_numpy()
            for seed in SEEDS:
                got = rate(x[i], z[j], haste.SIGNS, y, seed)
                signup = who.kyc_risk_rating[j].map({"low": 0, "medium": 1, "high": 2}).to_numpy() + np.random.default_rng(seed).random(j.sum()) * 1e-6
                got["signup"] = signup
                high = {name: top(s, HIGH) for name, s in got.items()}
                rows.append(pd.DataFrame({"customer": z.index[j], "place": b, "kind": kind, "seed": seed, "truth": haste.answers(b).reindex(z.index[j]).to_numpy(), **high}))
    return rows, sum(int(haste.answers(p).sum()) for p in haste.PLACES)


def rows_ibm() -> tuple[list[pd.DataFrame], int]:
    """Build on a random half of the customers and rate the other half."""
    x, kinds, truth = ibm.load()
    half = np.random.default_rng(7).random(len(x)) < 0.5
    rows = []
    for kind in ibm.KINDS:
        i, j = half & (kinds == kind).to_numpy(), ~half & (kinds == kind).to_numpy()
        for seed in SEEDS:
            got = rate(x[i], x[j], ibm.SIGNS, truth.to_numpy()[i], seed)
            rows.append(pd.DataFrame({"customer": x.index[j], "place": "ibm", "kind": kind, "seed": seed, "truth": truth.to_numpy()[j], **{n: top(s, HIGH) for n, s in got.items()}}))
    return rows, int(truth[~half].sum())


def summary(rows: list[pd.DataFrame], risky_expected: int, repeats: int = 1000) -> dict:
    """Share of risky customers rated high, averaged over seeds, with 95% ranges over customers."""
    all_rows = pd.concat(rows)
    names = [c for c in all_rows.columns if c not in ("customer", "place", "kind", "seed", "truth")]
    risky = all_rows[all_rows.truth].groupby(["place", "customer"])[names].mean()
    values = risky.to_numpy()
    assert len(values) == risky_expected, len(values)
    rng = np.random.default_rng(0)
    samples = np.array([values[rng.integers(len(values), size=len(values))].mean(axis=0) for _ in range(repeats)])
    span = lambda v: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]
    at = {n: i for i, n in enumerate(names)}
    gaps = {f"both_vs_{n}": {"gap": round(float((values[:, at["both"]] - values[:, at[n]]).mean()), 4), "range": span(samples[:, at["both"]] - samples[:, at[n]])} for n in names if n not in ("both",)}
    return {
        "customers": int(len(all_rows) / len(SEEDS)),
        "risky": len(values),
        "found": {n: {"share": round(float(values[:, i].mean()), 4), "range": span(samples[:, i])} for n, i in at.items()},
        "gaps": gaps,
    }


if __name__ == "__main__":
    name = sys.argv[1]
    result = summary(*{"haste": rows_haste, "ibm": rows_ibm}[name]())
    (OUT / f"{name}.json").write_text(json.dumps({"high": HIGH, "flagged": FLAGGED, **result}, indent=1) + "\n")
    print(name, result["customers"], result["risky"])
    for n, r in result["found"].items():
        print(f"  {n:14} {r}")
    for n, r in result["gaps"].items():
        print(f"  {n:22} {r}")
