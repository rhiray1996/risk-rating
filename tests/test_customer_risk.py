import numpy as np
import pandas as pd
import pytest

from customer_risk.haste import DAYS, behavior, quick_out
from customer_risk.rate import fit, reasons, score, sign_count, starting_labels, top


def test_quick_out_counts_money_once():
    day = np.array([0, 1, 1])
    assert quick_out(day, np.array([100.0, 0, 0]), np.array([0, 60.0, 0])) == pytest.approx(0.6)
    # One payment of 100 cannot cover two arrivals of 100.
    assert quick_out(np.array([0, 1, 1]), np.array([100.0, 100.0, 0]), np.array([0, 0, 100.0])) == pytest.approx(0.5)
    assert quick_out(np.array([0, 5]), np.array([100.0, 0]), np.array([0, 100.0])) == 0
    assert quick_out(np.array([DAYS]), np.array([10.0]), np.array([10.0])) == 1


def test_moves_between_own_accounts_are_ignored():
    customers = pd.DataFrame({"customer_id": ["a", "b"], "declared_monthly_income": [1000.0, 1000.0], "declared_annual_revenue": np.nan, "onboarding_date": "2025-01-01"})
    accounts = pd.DataFrame({"account_id": ["a1", "a2", "b1"], "customer_id": ["a", "a", "b"]})
    row = lambda account, way, amount, other, channel="p2p": {"account_id": account, "timestamp": "2026-01-02T00:00:00Z", "direction": way, "amount_base": amount, "channel": channel, "counterparty_account_id": other, "counterparty_id": np.nan}
    moves = pd.DataFrame([row("a1", "debit", 500, "a2"), row("a2", "credit", 500, "a1"), row("a1", "debit", 40, "b1"), row("b1", "credit", 40, "a1")])
    f = behavior(customers, accounts, moves)
    assert f.loc["a", ["money_in", "money_out"]].tolist() == [0, 40]
    assert f.loc["b", ["money_in", "senders"]].tolist() == [40, 1]


def test_top_and_signs():
    assert top(np.array([1.0, 3, 2, 0]), 0.5).tolist() == [False, True, True, False]
    f = pd.DataFrame({"x": [0.0] * 99 + [5], "y": [0.0] * 100})
    assert sign_count(f, ["x", "y"]).tolist() == [0] * 99 + [1]  # a sign nobody shows never counts


def test_labels_and_model():
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.lognormal(size=(400, 3)), columns=list("abc"))
    f.iloc[:15] *= 40
    labels = starting_labels(f, ["a", "b"], 0)
    both, odd, rules = labels["both"], labels["unusual"] == 1, labels["signs"] == 1
    assert ((both == 1) == (odd & rules)).all() and ((both == -1) == (odd ^ rules)).all()
    model = fit(f, both, 0)
    s = score(model, f)
    assert s[:15].mean() > s[15:].mean()
    why = reasons(model, f)
    assert why.shape == f.shape and np.allclose((why.sum(axis=1) - s).std(), 0, atol=1e-3)


def test_rate_never_returns_the_answer_itself():
    # An output named "truth" once overwrote the real answer in the results table.
    from customer_risk.experiment import rate

    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.lognormal(size=(300, 3)), columns=list("abc"))
    f.iloc[:15] *= 40
    out = rate(f, f, ["a", "b"], np.arange(300) < 15, 0)
    assert "truth" not in out and set(out) == {"unusual_alone", "signs_alone", "unusual", "signs", "both", "informed"}
