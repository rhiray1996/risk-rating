"""Make starting labels without the answer, train a model on them, and rate other customers."""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest

# All choices here were fixed before any result was compared with the hidden answer.
FLAGGED = 0.10  # share of customers each method may flag
SIGN_TOP = 0.05  # a sign counts when a customer is in the top 5% of their group for it
SIGNS_NEEDED = 2
PARAMS = {"max_depth": 3, "eta": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 2, "objective": "binary:logistic", "nthread": 8}
ROUNDS = 200


def unusual(features: pd.DataFrame, seed: int) -> np.ndarray:
    """Isolation Forest: higher means less like other customers of the same kind."""
    x = np.log1p(features.clip(lower=0))
    return -IsolationForest(n_estimators=300, random_state=seed, n_jobs=8).fit(x).score_samples(x)


def sign_count(features: pd.DataFrame, signs) -> np.ndarray:
    """How many warning signs a customer shows, compared with others of the same kind."""
    shown = [(features[s] > 0) & (features[s] > features[s].quantile(1 - SIGN_TOP)) for s in signs]
    return np.sum(shown, axis=0)


def top(scores: np.ndarray, share: float) -> np.ndarray:
    chosen = np.zeros(len(scores), dtype=bool)
    chosen[np.argsort(-scores, kind="stable")[: round(share * len(scores))]] = True
    return chosen


def starting_labels(features: pd.DataFrame, signs, seed: int) -> dict[str, np.ndarray]:
    """1 for risky, 0 for not, -1 for customers the two views disagree on."""
    odd = top(unusual(features, seed), FLAGGED)
    rules = sign_count(features, signs) >= SIGNS_NEEDED
    return {"unusual": odd.astype(int), "signs": rules.astype(int), "both": np.where(odd & rules, 1, np.where(odd | rules, -1, 0))}


def fit(features: pd.DataFrame, labels: np.ndarray, seed: int) -> xgb.Booster:
    keep = labels >= 0
    y = labels[keep]
    data = xgb.DMatrix(features[keep], y, weight=np.where(y == 1, (y == 0).sum() / max(1, (y == 1).sum()), 1.0))
    return xgb.train({**PARAMS, "seed": seed}, data, ROUNDS)


def score(model: xgb.Booster, features: pd.DataFrame) -> np.ndarray:
    return model.predict(xgb.DMatrix(features), output_margin=True)


def reasons(model: xgb.Booster, features: pd.DataFrame) -> pd.DataFrame:
    """SHAP values: how much each feature moved this customer's score."""
    values = model.predict(xgb.DMatrix(features), pred_contribs=True)
    return pd.DataFrame(values[:, :-1], features.index, features.columns)
