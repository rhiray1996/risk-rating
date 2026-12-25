"""Turn the Haste transactions into one row of behavior per customer."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1] / "data" / "haste"
PLACES = ("fintech", "credit_union")
DAYS = 120
CASH_IN = ["cash_deposit"]
CASH_OUT = ["atm", "cash_withdrawal"]
TRANSFERS = ["ach", "wire", "international_wire", "p2p", "zelle_like"]

# Warning signs named in public guidance on money laundering. None comes from a bank's own rules.
SIGNS = {
    "in_vs_declared": "More money coming in than declared income or revenue explains",
    "quick_out": "Money leaves within a day or two of arriving",
    "cash_in_count": "Frequent cash deposits",
    "abroad": "Large payments to or from other countries",
    "senders": "Many different people paying in",
    "crypto_out": "Money sent to crypto exchanges",
}


def quick_out(day: np.ndarray, credit: np.ndarray, debit: np.ndarray) -> float:
    """Share of incoming money matched by outgoing money on the same day or the next."""
    into = np.bincount(day, credit, DAYS + 1)
    left = np.bincount(day, debit, DAYS + 1)
    moved = 0.0
    for d in np.flatnonzero(into):
        need = into[d]
        for e in (d, d + 1):
            if e <= DAYS:
                take = min(need, left[e])
                left[e] -= take
                need -= take
                moved += take
    return moved / into.sum() if into.sum() else 0.0


def behavior(customers: pd.DataFrame, accounts: pd.DataFrame, moves: pd.DataFrame) -> pd.DataFrame:
    """Features use only what a bank can see. The answer key is never read here."""
    owner = accounts.set_index("account_id").customer_id
    t = moves.assign(customer=moves.account_id.map(owner), other=moves.counterparty_account_id.map(owner))
    t = t[t.customer != t.other]  # drop moves between a customer's own accounts
    when = pd.to_datetime(t.timestamp, utc=True)
    t = t.assign(day=(when - when.min()).dt.days, party=t.other.fillna(t.counterparty_id))
    credit, debit = t[t.direction == "credit"], t[t.direction == "debit"]
    ids = pd.Index(customers.customer_id, name="customer_id")
    total = lambda rows: rows.groupby("customer").amount_base.sum().reindex(ids, fill_value=0.0)
    count = lambda rows: rows.groupby("customer").size().reindex(ids, fill_value=0).astype(float)
    parties = lambda rows: rows.groupby("customer").party.nunique().reindex(ids, fill_value=0).astype(float)
    of = lambda rows, channels: rows[rows.channel.isin(channels)]

    f = pd.DataFrame(index=ids)
    f["money_in"], f["money_out"] = total(credit), total(debit)
    f["count_in"], f["count_out"] = count(credit), count(debit)
    c = customers.set_index("customer_id")
    declared = c.declared_monthly_income.fillna(c.declared_annual_revenue / 12)
    f["in_vs_declared"] = f.money_in / (DAYS / 30) / declared.clip(lower=100)
    f["cash_in"], f["cash_in_count"] = total(of(credit, CASH_IN)), count(of(credit, CASH_IN))
    f["cash_out"] = total(of(debit, CASH_OUT))
    f["abroad"] = total(of(t, ["international_wire"]))
    f["crypto_out"] = total(of(debit, ["crypto_exchange"]))
    # Domestic wires are left out on purpose. In this simulation about 9 in 10 risky people use them and
    # about 1 in 100 honest people do, so a model would learn the simulation and not the behavior.
    f["senders"], f["receivers"] = parties(of(credit, TRANSFERS)), parties(of(debit, TRANSFERS))
    f["largest_in"] = credit.groupby("customer").amount_base.max().reindex(ids, fill_value=0.0)
    f["card_share"] = total(of(debit, ["card"])) / f.money_out.clip(lower=1)
    late = total(credit[credit.day >= DAYS / 2])
    f["late_share"] = (late / f.money_in.clip(lower=1)).where(f.money_in > 0, 0.5)
    pay = t[t.channel != "payroll"]
    f["quick_out"] = pd.Series(
        {k: quick_out(g.day.to_numpy(), g.amount_base.where(g.direction == "credit", 0).to_numpy(), g.amount_base.where(g.direction == "debit", 0).to_numpy()) for k, g in pay.groupby("customer")}
    ).reindex(ids, fill_value=0.0)
    f["account_years"] = (pd.Timestamp("2026-01-01") - pd.to_datetime(c.onboarding_date)).dt.days / 365
    return f


def load(place: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Behavior, kind of customer, and the customer table."""
    read = lambda name: pd.read_csv(ROOT / place / "data" / f"{name}.csv", low_memory=False)
    customers = read("customers")
    features = behavior(customers, read("accounts"), read("transactions"))
    customers = customers.set_index("customer_id")
    return features, customers.customer_type, customers


def answers(place: str) -> pd.Series:
    """The hidden answer. Used only to score results at the end."""
    return pd.read_csv(ROOT / place / "answer_key" / "customer_labels.csv", index_col="customer_id").is_illicit.astype(bool)
