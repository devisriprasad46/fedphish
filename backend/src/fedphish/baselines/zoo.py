"""Baseline model zoo for the main comparison table.

Design rule: **use the real libraries whenever they are installed.**

A reviewer will not accept "our own logistic regression" as a baseline, and
rightly so -- a weak baseline makes a strong result meaningless. So when
scikit-learn, LightGBM and XGBoost are available (the normal case, and what
``requirements.txt`` installs) every baseline is the canonical library
implementation, tuned properly.

The pure-NumPy reference implementations below are a *fallback only*. They
exist so the pipeline still produces a complete comparison table on a bare
Python install, and so the results in the paper can be reproduced by someone
who cannot install a compiler. They are never used when the libraries are
present.

What is deliberately **not** here: our own method. ``FedHistGBDT`` cannot be a
library call, because no library performs federated per-bin histogram
aggregation with differentially private noise added between the clients and the
server. Calling ``LGBMClassifier.fit`` on pooled data would be centralized
training wearing a federated label -- which is precisely the flaw this project
exists to fix. Centralized LightGBM appears here as the *upper bound* our
federated method is measured against.
"""

from __future__ import annotations

import logging
import time
import warnings
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

LOGGER = logging.getLogger("fedphish.baselines")

EPS = 1e-12


# ---------------------------------------------------------------------------
# Optional dependency probing (done once, reported clearly)
# ---------------------------------------------------------------------------
def _probe(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:  # pragma: no cover - depends on the host environment
        return False


HAS_SKLEARN = _probe("sklearn")
HAS_LIGHTGBM = _probe("lightgbm")
HAS_XGBOOST = _probe("xgboost")


def available_libraries() -> Dict[str, bool]:
    """Report which baseline libraries were found, for the run manifest."""
    return {
        "scikit-learn": HAS_SKLEARN,
        "lightgbm": HAS_LIGHTGBM,
        "xgboost": HAS_XGBOOST,
    }


# ---------------------------------------------------------------------------
# Shared preprocessing
# ---------------------------------------------------------------------------
class StandardizingImputer:
    """Median imputation followed by z-scoring, fitted on training data only.

    Tree models handle missing values natively and skip this. Linear and neural
    models cannot, so they get imputation -- but the statistics are learned from
    the training split alone. The original project computed medians over the
    training and evaluation data together, which leaks the test distribution
    into preprocessing.
    """

    def __init__(self) -> None:
        self.median_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardizingImputer":
        X = np.asarray(X, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(X, axis=0)
        self.median_ = np.where(np.isfinite(median), median, 0.0)
        filled = self._fill(X)
        self.mean_ = filled.mean(axis=0)
        scale = filled.std(axis=0)
        self.scale_ = np.where(scale > EPS, scale, 1.0)
        return self

    def _fill(self, X: np.ndarray) -> np.ndarray:
        assert self.median_ is not None
        out = np.array(X, dtype=np.float64, copy=True)
        missing = ~np.isfinite(out)
        if missing.any():
            out[missing] = np.take(self.median_, np.where(missing)[1])
        return out

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        return (self._fill(np.asarray(X, dtype=np.float64)) - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=np.float64)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


# ---------------------------------------------------------------------------
# Library-backed wrapper
# ---------------------------------------------------------------------------
class LibraryModel:
    """Adapter giving every library estimator the same three-method interface.

    ``needs_dense`` controls whether the estimator receives imputed, scaled
    features. Gradient-boosting libraries handle NaN natively and learn a
    default direction per split, so they get the raw matrix -- exactly the same
    missing-value treatment our own method uses, which keeps the comparison fair.
    """

    def __init__(self, name: str, estimator: object, needs_dense: bool = False) -> None:
        self.name = name
        self.estimator = estimator
        self.needs_dense = needs_dense
        self.prep: Optional[StandardizingImputer] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LibraryModel":
        if self.needs_dense:
            self.prep = StandardizingImputer().fit(X)
            X = self.prep.transform(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.estimator.fit(np.asarray(X), np.asarray(y).ravel())  # type: ignore[attr-defined]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.needs_dense and self.prep is not None:
            X = self.prep.transform(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probability = self.estimator.predict_proba(np.asarray(X))  # type: ignore[attr-defined]
        probability = np.asarray(probability)
        if probability.ndim == 2:
            probability = probability[:, -1]
        return np.clip(probability.ravel().astype(np.float64), EPS, 1.0 - EPS)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int8)


# ---------------------------------------------------------------------------
# Pure-NumPy fallbacks (used only when the libraries are absent)
# ---------------------------------------------------------------------------
class LogisticRegression:
    """L2-regularised logistic regression trained with Adam."""

    def __init__(
        self, l2: float = 1e-4, n_iters: int = 400, learning_rate: float = 0.1, seed: int = 0
    ) -> None:
        self.name = "Logistic Regression"
        self.l2 = l2
        self.n_iters = n_iters
        self.learning_rate = learning_rate
        self.seed = seed
        self.prep = StandardizingImputer()
        self.weights_: Optional[np.ndarray] = None
        self.bias_ = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        Z = self.prep.fit_transform(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        n, d = Z.shape
        w = np.zeros(d)
        b = 0.0
        mw, vw = np.zeros(d), np.zeros(d)
        mb = vb = 0.0
        beta1, beta2 = 0.9, 0.999

        for step in range(1, self.n_iters + 1):
            p = _sigmoid(Z @ w + b)
            residual = p - y
            gw = Z.T @ residual / n + self.l2 * w
            gb = float(residual.mean())

            mw = beta1 * mw + (1 - beta1) * gw
            vw = beta2 * vw + (1 - beta2) * gw * gw
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * gb * gb
            mw_hat = mw / (1 - beta1**step)
            vw_hat = vw / (1 - beta2**step)
            mb_hat = mb / (1 - beta1**step)
            vb_hat = vb / (1 - beta2**step)

            w -= self.learning_rate * mw_hat / (np.sqrt(vw_hat) + 1e-8)
            b -= self.learning_rate * mb_hat / (np.sqrt(vb_hat) + 1e-8)

        self.weights_, self.bias_ = w, b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.weights_ is not None
        return np.clip(
            _sigmoid(self.prep.transform(X) @ self.weights_ + self.bias_), EPS, 1 - EPS
        )

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int8)


class MLPClassifier:
    """One-hidden-layer ReLU network trained with mini-batch Adam."""

    def __init__(
        self,
        hidden: int = 64,
        n_epochs: int = 18,
        batch_size: int = 512,
        learning_rate: float = 3e-3,
        l2: float = 1e-5,
        seed: int = 0,
    ) -> None:
        self.name = "MLP (1 hidden layer)"
        self.hidden = hidden
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.l2 = l2
        self.seed = seed
        self.prep = StandardizingImputer()
        self.params_: Optional[Dict[str, np.ndarray]] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPClassifier":
        Z = self.prep.fit_transform(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        n, d = Z.shape
        rng = np.random.default_rng(self.seed)

        params = {
            "W1": rng.normal(0, np.sqrt(2.0 / d), size=(d, self.hidden)),
            "b1": np.zeros(self.hidden),
            "W2": rng.normal(0, np.sqrt(2.0 / self.hidden), size=(self.hidden, 1)),
            "b2": np.zeros(1),
        }
        state = {k: {"m": np.zeros_like(v), "v": np.zeros_like(v)} for k, v in params.items()}
        beta1, beta2 = 0.9, 0.999
        step = 0

        for _ in range(self.n_epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = order[start : start + self.batch_size]
                Zb, yb = Z[batch], y[batch]
                m = Zb.shape[0]

                pre = Zb @ params["W1"] + params["b1"]
                act = np.maximum(pre, 0.0)
                logit = (act @ params["W2"] + params["b2"]).ravel()
                p = _sigmoid(logit)

                d_logit = ((p - yb) / m).reshape(-1, 1)
                grads = {
                    "W2": act.T @ d_logit + self.l2 * params["W2"],
                    "b2": d_logit.sum(axis=0),
                }
                d_act = d_logit @ params["W2"].T
                d_pre = d_act * (pre > 0)
                grads["W1"] = Zb.T @ d_pre + self.l2 * params["W1"]
                grads["b1"] = d_pre.sum(axis=0)

                step += 1
                for key in params:
                    st = state[key]
                    g = grads[key]
                    st["m"] = beta1 * st["m"] + (1 - beta1) * g
                    st["v"] = beta2 * st["v"] + (1 - beta2) * g * g
                    m_hat = st["m"] / (1 - beta1**step)
                    v_hat = st["v"] / (1 - beta2**step)
                    params[key] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)

        self.params_ = params
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.params_ is not None
        Z = self.prep.transform(X)
        act = np.maximum(Z @ self.params_["W1"] + self.params_["b1"], 0.0)
        logit = (act @ self.params_["W2"] + self.params_["b2"]).ravel()
        return np.clip(_sigmoid(logit), EPS, 1 - EPS)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int8)


class GaussianNaiveBayes:
    """Gaussian naive Bayes; the cheapest sensible reference point."""

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.name = "Gaussian Naive Bayes"
        self.var_smoothing = var_smoothing
        self.prep = StandardizingImputer()
        self.theta_: Optional[np.ndarray] = None
        self.sigma_: Optional[np.ndarray] = None
        self.prior_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        Z = self.prep.fit_transform(X)
        y = np.asarray(y).ravel().astype(int)
        classes = np.array([0, 1])
        self.theta_ = np.stack([Z[y == c].mean(axis=0) for c in classes])
        variance = np.stack([Z[y == c].var(axis=0) for c in classes])
        self.sigma_ = variance + self.var_smoothing + 1e-6
        self.prior_ = np.array([float((y == c).mean()) for c in classes])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.theta_ is not None and self.sigma_ is not None and self.prior_ is not None
        Z = self.prep.transform(X)
        log_joint = []
        for c in (0, 1):
            residual = Z - self.theta_[c]
            log_likelihood = -0.5 * np.sum(
                np.log(2.0 * np.pi * self.sigma_[c]) + residual**2 / self.sigma_[c], axis=1
            )
            log_joint.append(np.log(self.prior_[c] + EPS) + log_likelihood)
        stacked = np.stack(log_joint, axis=1)
        stacked -= stacked.max(axis=1, keepdims=True)
        odds = np.exp(stacked)
        return np.clip(odds[:, 1] / odds.sum(axis=1), EPS, 1 - EPS)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int8)


class RandomForest:
    """Bagged histogram decision trees with Gini splitting.

    Features are pre-binned once into ``max_bins`` buckets, so each split scan
    is a ``bincount`` over integer codes rather than a sort. Missing values get
    their own bin and are routed by whichever side lowers impurity.
    """

    def __init__(
        self,
        n_estimators: int = 60,
        max_depth: int = 12,
        min_samples_leaf: int = 5,
        max_bins: int = 32,
        max_features: str = "sqrt",
        seed: int = 0,
    ) -> None:
        self.name = "Random Forest"
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.max_features = max_features
        self.seed = seed
        self.edges_: Optional[List[np.ndarray]] = None
        self.trees_: List[Dict] = []

    def _bin(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        if fit:
            self.edges_ = []
            for j in range(d):
                column = X[:, j]
                finite = column[np.isfinite(column)]
                if finite.size == 0:
                    self.edges_.append(np.array([0.0]))
                    continue
                quantiles = np.linspace(0, 100, self.max_bins)[1:-1]
                edges = np.unique(np.percentile(finite, quantiles))
                self.edges_.append(edges if edges.size else np.array([float(finite[0])]))
        assert self.edges_ is not None
        codes = np.empty((n, d), dtype=np.uint8)
        for j in range(d):
            column = X[:, j]
            code = np.searchsorted(self.edges_[j], column, side="left").astype(np.uint8)
            code[~np.isfinite(column)] = self.max_bins - 1
            codes[:, j] = np.minimum(code, self.max_bins - 1)
        return codes

    def _grow(
        self, codes: np.ndarray, y: np.ndarray, rows: np.ndarray, depth: int, rng, n_try: int
    ) -> Dict:
        positive = float(y[rows].sum())
        total = float(rows.size)
        value = positive / max(total, 1.0)

        if depth >= self.max_depth or rows.size < 2 * self.min_samples_leaf or positive in (0.0, total):
            return {"leaf": True, "value": value}

        candidates = rng.choice(codes.shape[1], size=min(n_try, codes.shape[1]), replace=False)
        parent_impurity = 1.0 - (value**2 + (1 - value) ** 2)
        best = None

        for j in candidates:
            column = codes[rows, j]
            counts = np.bincount(column, minlength=self.max_bins).astype(np.float64)
            positives = np.bincount(
                column, weights=y[rows].astype(np.float64), minlength=self.max_bins
            )
            left_n = np.cumsum(counts)[:-1]
            left_p = np.cumsum(positives)[:-1]
            right_n = total - left_n
            right_p = positive - left_p

            valid = (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)
            if not valid.any():
                continue

            pl = np.divide(left_p, left_n, out=np.zeros_like(left_n), where=left_n > 0)
            pr = np.divide(right_p, right_n, out=np.zeros_like(right_n), where=right_n > 0)
            gini_left = 1.0 - (pl**2 + (1 - pl) ** 2)
            gini_right = 1.0 - (pr**2 + (1 - pr) ** 2)
            weighted = (left_n * gini_left + right_n * gini_right) / total
            gain = np.where(valid, parent_impurity - weighted, -np.inf)

            index = int(np.argmax(gain))
            if np.isfinite(gain[index]) and (best is None or gain[index] > best[0]):
                best = (float(gain[index]), int(j), int(index))

        if best is None or best[0] <= 1e-12:
            return {"leaf": True, "value": value}

        _, feature, threshold = best
        mask = codes[rows, feature] <= threshold
        left_rows, right_rows = rows[mask], rows[~mask]
        if left_rows.size == 0 or right_rows.size == 0:
            return {"leaf": True, "value": value}

        return {
            "leaf": False,
            "feature": feature,
            "threshold": threshold,
            "left": self._grow(codes, y, left_rows, depth + 1, rng, n_try),
            "right": self._grow(codes, y, right_rows, depth + 1, rng, n_try),
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForest":
        codes = self._bin(X, fit=True)
        y = np.asarray(y).ravel().astype(np.int8)
        n, d = codes.shape
        rng = np.random.default_rng(self.seed)
        n_try = max(1, int(np.sqrt(d))) if self.max_features == "sqrt" else d

        self.trees_ = []
        for _ in range(self.n_estimators):
            bootstrap = rng.integers(0, n, size=n)
            self.trees_.append(self._grow(codes, y, bootstrap, 0, rng, n_try))
        return self

    @staticmethod
    def _apply(tree: Dict, codes: np.ndarray) -> np.ndarray:
        out = np.empty(codes.shape[0], dtype=np.float64)
        stack = [(tree, np.arange(codes.shape[0]))]
        while stack:
            node, rows = stack.pop()
            if node["leaf"]:
                out[rows] = node["value"]
                continue
            mask = codes[rows, node["feature"]] <= node["threshold"]
            stack.append((node["left"], rows[mask]))
            stack.append((node["right"], rows[~mask]))
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        codes = self._bin(X, fit=False)
        total = np.zeros(codes.shape[0], dtype=np.float64)
        for tree in self.trees_:
            total += self._apply(tree, codes)
        return np.clip(total / max(len(self.trees_), 1), EPS, 1 - EPS)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int8)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_numpy_baselines(seed: int = 0, fast: bool = False) -> List[Tuple[str, object]]:
    """Return the always-available baselines: linear, neural, probabilistic, bagged.

    Uses scikit-learn implementations when installed and falls back to the
    NumPy versions otherwise. The set of algorithms compared is identical
    either way, so the table has the same rows on any machine.
    """
    if HAS_SKLEARN:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression as SkLogisticRegression
        from sklearn.naive_bayes import GaussianNB
        from sklearn.neural_network import MLPClassifier as SkMLPClassifier

        return [
            (
                "logistic_regression",
                LibraryModel(
                    "Logistic Regression",
                    SkLogisticRegression(max_iter=1000, C=1.0, random_state=seed, n_jobs=-1),
                    needs_dense=True,
                ),
            ),
            (
                "naive_bayes",
                LibraryModel("Gaussian Naive Bayes", GaussianNB(), needs_dense=True),
            ),
            (
                "mlp",
                LibraryModel(
                    "MLP (1 hidden layer)",
                    SkMLPClassifier(
                        hidden_layer_sizes=(64,),
                        max_iter=60 if fast else 200,
                        early_stopping=True,
                        n_iter_no_change=10,
                        random_state=seed,
                    ),
                    needs_dense=True,
                ),
            ),
            (
                "random_forest",
                LibraryModel(
                    "Random Forest",
                    RandomForestClassifier(
                        n_estimators=100 if fast else 300,
                        max_depth=None,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=seed,
                    ),
                    needs_dense=True,
                ),
            ),
        ]

    LOGGER.warning(
        "scikit-learn not found; using the NumPy reference baselines. "
        "Install requirements.txt for the library implementations."
    )
    return [
        ("logistic_regression", LogisticRegression(n_iters=200 if fast else 400, seed=seed)),
        ("naive_bayes", GaussianNaiveBayes()),
        ("mlp", MLPClassifier(n_epochs=8 if fast else 18, seed=seed)),
        (
            "random_forest",
            RandomForest(
                n_estimators=25 if fast else 60, max_depth=10 if fast else 12, seed=seed
            ),
        ),
    ]


def optional_library_baselines(seed: int = 0) -> List[Tuple[str, object]]:
    """Return the gradient-boosting competitors.

    These are the baselines that actually matter. Centralized LightGBM is the
    upper bound: it sees every client's raw data at once, which is exactly what
    federation forbids. Matching it is the strongest possible result for our
    method, and the gap to it is the honest cost of privacy.
    """
    models: List[Tuple[str, object]] = []

    if HAS_LIGHTGBM:
        import lightgbm as lgb

        models.append(
            (
                "lightgbm_centralized",
                LibraryModel(
                    "LightGBM (centralized, upper bound)",
                    lgb.LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.1,
                        num_leaves=31,
                        max_depth=8,
                        reg_lambda=1.0,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        random_state=seed,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            )
        )

    if HAS_XGBOOST:
        import xgboost as xgb

        models.append(
            (
                "xgboost_centralized",
                LibraryModel(
                    "XGBoost (centralized)",
                    xgb.XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.1,
                        max_depth=6,
                        reg_lambda=1.0,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        tree_method="hist",
                        eval_metric="logloss",
                        random_state=seed,
                        n_jobs=-1,
                        verbosity=0,
                    ),
                ),
            )
        )

    if HAS_SKLEARN:
        from sklearn.ensemble import HistGradientBoostingClassifier

        models.append(
            (
                "sklearn_hist_gbdt",
                LibraryModel(
                    "HistGradientBoosting (centralized)",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        learning_rate=0.1,
                        max_leaf_nodes=31,
                        l2_regularization=1.0,
                        random_state=seed,
                    ),
                ),
            )
        )

    if not models:
        LOGGER.warning(
            "No gradient-boosting library found. The comparison table will omit "
            "the centralized upper bound; install requirements.txt to include it."
        )
    return models


def fit_and_time(model: object, X: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    """Fit a baseline and record wall-clock training time."""
    started = time.perf_counter()
    model.fit(X, y)  # type: ignore[attr-defined]
    elapsed = time.perf_counter() - started
    return {
        "model": model,
        "name": getattr(model, "name", type(model).__name__),
        "fit_seconds": float(elapsed),
        "n_train_rows": int(np.asarray(y).size),
    }


__all__ = [
    "GaussianNaiveBayes",
    "LibraryModel",
    "LogisticRegression",
    "MLPClassifier",
    "RandomForest",
    "StandardizingImputer",
    "available_libraries",
    "build_numpy_baselines",
    "fit_and_time",
    "optional_library_baselines",
]
