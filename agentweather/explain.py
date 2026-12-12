"""SHAP and LIME explanations for the tabular forecasters.

SHAP (global and local):
* Tree models (Random Forest, HistGradientBoosting) -> ``shap.TreeExplainer`` (exact, fast).
* Ridge / Logistic pipelines -> exact linear SHAP: coef_j * (x_j - mean_j) in the scaled space
  (log-odds for the classifier). This is what ``shap.LinearExplainer`` computes, without its overhead.
* Sequence models (SARIMAX, LSTM) are not explained per feature: SARIMAX is interpretable through
  its seasonal/ARMA components, and for the LSTM we report the SHAP of the best tabular model.

LIME (local): fits a sparse linear surrogate around one forecast row on perturbed samples. LIME's default
(quartile-discretised features, samples drawn from the whole training distribution) fits poorly here: the 180
features are strongly correlated (lags, rolling means), so independent perturbations create unrealistic rows,
and the surrogate's R² on the deployed tree models was 0.01–0.2. Sampling around the instance with continuous
features raised it to 0.4–0.8, so that is used; each weight is the change in the forecast for a
1-standard-deviation change of the feature near this row. LIME and SHAP answer the same question by different
methods; ``compare_local`` reports how much their top features agree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .modeling import TabularForecaster


def shap_values(forecaster: TabularForecaster, X: pd.DataFrame, background: pd.DataFrame) -> np.ndarray:
    est = forecaster.estimator
    if hasattr(est, "steps"):  # StandardScaler + linear model
        scaler, model = est.steps[0][1], est.steps[-1][1]
        Xs = scaler.transform(X)
        Bs = scaler.transform(background)
        coef = np.ravel(model.coef_)
        return (Xs - Bs.mean(axis=0)) * coef

    import shap

    explainer = shap.TreeExplainer(est)
    values = explainer.shap_values(X, check_additivity=False)
    if isinstance(values, list):  # older shap: one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:  # (rows, features, classes)
        values = values[:, :, 1]
    return values


def global_importance(forecaster: TabularForecaster, X: pd.DataFrame, background: pd.DataFrame,
                      top: int = 15) -> dict[str, float]:
    """Mean |SHAP| per feature, highest first."""
    vals = shap_values(forecaster, X, background)
    imp = pd.Series(np.abs(vals).mean(axis=0), index=forecaster.features).sort_values(ascending=False)
    return {k: float(v) for k, v in imp.head(top).items()}


def local_explanation(forecaster: TabularForecaster, row: pd.DataFrame, background: pd.DataFrame,
                      top: int = 8) -> dict[str, float]:
    """Signed SHAP contributions for one forecast row (used by the dashboard / agents)."""
    vals = shap_values(forecaster, row[forecaster.features], background[forecaster.features])[0]
    s = pd.Series(vals, index=forecaster.features)
    return {k: float(s[k]) for k in s.abs().sort_values(ascending=False).head(top).index}


def lime_explanation(forecaster: TabularForecaster, row: pd.DataFrame, training: pd.DataFrame, target: str,
                     top: int = 8, num_samples: int = 3000, seed: int = 0) -> dict:
    """LIME explanation of one forecast row: feature -> weight (per 1 SD), the surrogate's fit (R²) and prediction."""
    from lime.lime_tabular import LimeTabularExplainer

    features = forecaster.features
    train = training[features].astype(float)
    explainer = LimeTabularExplainer(train.to_numpy(), feature_names=features, mode="regression",
                                     discretize_continuous=False, sample_around_instance=True, random_state=seed)

    def predict(x: np.ndarray) -> np.ndarray:
        return forecaster.predict(pd.DataFrame(x, columns=features), target)

    exp = explainer.explain_instance(row[features].astype(float).to_numpy()[0], predict, num_features=top,
                                     num_samples=num_samples)
    label = 1 if 1 in exp.local_exp else next(iter(exp.local_exp))
    return {"rules": [[rule, float(w)] for rule, w in exp.as_list(label=label)],
            "features": [features[int(i)] for i, _ in exp.local_exp[label]],
            "intercept": float(exp.intercept[label]), "surrogate_r2": float(exp.score),
            "model_prediction": float(predict(row[features].astype(float).to_numpy())[0])}


def compare_local(shap_local: dict[str, float], lime_features: list[str]) -> dict:
    """Agreement of the top features of SHAP and LIME for the same row (Jaccard overlap and shared features)."""
    s, l_ = list(shap_local)[: len(lime_features)], list(lime_features)
    shared = [f for f in s if f in l_]
    union = set(s) | set(l_)
    return {"jaccard": round(len(shared) / len(union), 3) if union else float("nan"), "shared": shared,
            "top1_match": bool(s and l_ and s[0] == l_[0])}


def plot_importance(importance: dict[str, float], title: str, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names, vals = list(importance)[::-1], list(importance.values())[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(names) + 1))
    ax.barh(names, vals, color="#3b6fb6")
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
