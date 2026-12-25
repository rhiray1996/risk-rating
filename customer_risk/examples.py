"""Pick simulated customers for the website, with their ratings and the reasons."""

import json

import numpy as np
import pandas as pd

from . import haste
from .experiment import HIGH, OUT
from .rate import fit, reasons, score, top, unusual

MEDIUM = 0.20  # the next 20% are rated medium
REVIEWED = 0.05
SEED = 0


def levels(scores: np.ndarray) -> np.ndarray:
    return np.where(top(scores, HIGH), "high", np.where(top(scores, HIGH + MEDIUM), "medium", "low"))


def main() -> list[dict]:
    data = {p: haste.load(p) for p in haste.PLACES}
    cards = []
    for a, b in (haste.PLACES, haste.PLACES[::-1]):
        (x, kx, _), (z, kz, who) = data[a], data[b]
        key = pd.read_csv(haste.ROOT / b / "answer_key" / "customer_labels.csv", index_col="customer_id")
        for kind in ("individual", "business"):
            train, test = x[(kx == kind).to_numpy()], z[(kz == kind).to_numpy()]
            order = np.argsort(-unusual(train, SEED), kind="stable")[: round(REVIEWED * len(train))]
            labels = np.zeros(len(train), dtype=int)
            labels[order] = haste.answers(a).reindex(train.index).to_numpy()[order]
            model = fit(train, labels, SEED)
            card = who.loc[test.index].join(key[["is_illicit", "actor_role"]]).join(test)
            card["place"], card["reviewed"], card["unusual"] = b, levels(score(model, test)), levels(unusual(test, SEED))
            why = reasons(model, test)
            card_why = lambda row: {"up": [n for n in row[row > 0].nlargest(2).index], "down": [n for n in row[row < 0].nsmallest(2).index]}
            card["why"] = [card_why(row) for _, row in why.iterrows()]
            cards.append(card)
    everyone = pd.concat(cards).reset_index(names="customer_id")
    rng = np.random.default_rng(7)
    role = everyone.actor_role.fillna("")
    bad = everyone.is_illicit.astype(bool)
    pools = {"risky": bad, "alike": ~bad & role.str.startswith("lookalike"), "plain": ~bad & (role == "")}
    # Random picks: 6 risky, 3 honest customers built to look risky, 3 ordinary ones.
    chosen = np.concatenate([rng.choice(np.flatnonzero(pools[k]), n, replace=False) for k, n in (("risky", 6), ("alike", 3), ("plain", 3))])
    rng.shuffle(chosen)
    rows = []
    for i in chosen:
        c = everyone.iloc[i]
        text = lambda v: None if pd.isna(v) else str(v)
        rows.append({
            "type": c.customer_type, "occupation": text(c.occupation), "industry": text(c.industry_code),
            "declared": round(float(c.declared_monthly_income if c.customer_type == "individual" else c.declared_annual_revenue / 12)),
            "years": round(float(c.account_years), 1), "signup": c.kyc_risk_rating, "unusual": c.unusual, "reviewed": c.reviewed,
            "risky": bool(c.is_illicit), "role": text(c.actor_role), "why": c.why,
            **{k: round(float(c[k]), 2) for k in ("money_in", "in_vs_declared", "quick_out", "cash_in", "cash_in_count", "abroad", "senders", "crypto_out")},
        })
    (OUT / "examples.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


if __name__ == "__main__":
    for row in main():
        print(row)
