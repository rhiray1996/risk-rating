"""Turn the IBM transactions into one row of behavior per customer, for a larger second check."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1] / "data"
END = "2022/09/11"  # after this date almost every payment is laundering, which would give the answer away
KINDS = ["Partnership", "Corporation", "Sole Proprietorship"]
SIGNS = {
    "quick_out": "Money leaves within a day or two of arriving",
    "cash": "Large cash payments",
    "other_currency": "Payments that change currency",
    "senders": "Many different accounts paying in",
    "receivers": "Paying many different accounts",
    "crypto": "Bitcoin payments",
}
RATES = {  # rough US dollar values, only to put amounts on one scale
    "US Dollar": 1, "Euro": 1.0, "Swiss Franc": 1.0, "Yuan": 0.14, "Shekel": 0.29, "Rupee": 0.0125, "UK Pound": 1.15, "Ruble": 0.0165,
    "Yen": 0.007, "Bitcoin": 20000, "Canadian Dollar": 0.76, "Australian Dollar": 0.68, "Mexican Peso": 0.05, "Saudi Riyal": 0.27, "Brazil Real": 0.19,
}


def load() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Behavior, kind of customer, and the hidden answer."""
    names = ["time", "from_bank", "from", "to_bank", "to", "received", "received_in", "paid", "paid_in", "format", "bad"]
    t = pd.read_csv(ROOT / "ibm_trans.csv", header=0, names=names, dtype={"from_bank": "int64", "to_bank": "int64"})
    t = t[t.time < END]
    a = pd.read_csv(ROOT / "ibm_accounts.csv").drop_duplicates(["Bank ID", "Account Number"])
    owner = pd.Series(a["Entity ID"].to_numpy(), pd.MultiIndex.from_arrays([a["Bank ID"], a["Account Number"]]))
    kind = a.assign(kind=a["Entity Name"].str.replace(r" #.*", "", regex=True)).drop_duplicates("Entity ID").set_index("Entity ID").kind
    t["payer"] = owner.reindex(pd.MultiIndex.from_arrays([t.from_bank, t["from"]])).to_numpy()
    t["payee"] = owner.reindex(pd.MultiIndex.from_arrays([t.to_bank, t["to"]])).to_numpy()
    missing = (set(t.paid_in) | set(t.received_in)) - set(RATES)
    assert not missing, missing
    t["usd"] = t.paid * t.paid_in.map(RATES)
    t["day"] = t.time.str[8:10].astype(int)
    bad = t[t.bad == 1]
    t = t[t.payer != t.payee]
    ids = pd.Index(kind.index[kind.isin(KINDS)], name="customer")
    ids = ids[ids.isin(t.payer) | ids.isin(t.payee)]
    both = pd.concat([t.assign(who=t.payer), t.assign(who=t.payee)])
    total = lambda rows, by: rows.groupby(by).usd.sum().reindex(ids, fill_value=0.0)
    count = lambda rows, by: rows.groupby(by).size().reindex(ids, fill_value=0).astype(float)

    f = pd.DataFrame(index=ids)
    f["money_in"], f["money_out"] = total(t, "payee"), total(t, "payer")
    f["count_in"], f["count_out"] = count(t, "payee"), count(t, "payer")
    f["largest_in"] = t.groupby("payee").usd.max().reindex(ids, fill_value=0.0)
    f["largest_out"] = t.groupby("payer").usd.max().reindex(ids, fill_value=0.0)
    f["senders"] = t.groupby("payee").payer.nunique().reindex(ids, fill_value=0).astype(float)
    f["receivers"] = t.groupby("payer").payee.nunique().reindex(ids, fill_value=0).astype(float)
    # ACH is left out on purpose: most simulated laundering uses it, which gives risky customers away.
    for name, form in {"cash": "Cash", "crypto": "Bitcoin", "cheque": "Cheque", "card": "Credit Card", "wire": "Wire"}.items():
        f[name] = total(both[both.format == form], "who")
    f["other_currency"] = total(both[both.paid_in != both.received_in], "who")
    into = t.groupby(["payee", "day"]).usd.sum().unstack(fill_value=0.0).reindex(ids, fill_value=0.0).to_numpy()
    left = t.groupby(["payer", "day"]).usd.sum().unstack(fill_value=0.0).reindex(ids, fill_value=0.0).to_numpy().copy()
    moved = np.zeros(len(ids))
    for d in range(into.shape[1]):
        need = into[:, d].copy()
        for e in (d, d + 1):
            if e < left.shape[1]:
                take = np.minimum(need, left[:, e])
                left[:, e] -= take
                need -= take
                moved += take
    f["quick_out"] = moved / f.money_in.clip(lower=1).to_numpy()
    truth = pd.Series(ids.isin(bad.payer) | ids.isin(bad.payee), ids)
    return f, kind.reindex(ids), truth
