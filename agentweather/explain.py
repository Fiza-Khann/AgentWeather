"""SHAP explanations for the tabular forecasters.

* Tree models (Random Forest, HistGradientBoosting) -> ``shap.TreeExplainer`` (exact, fast).
* Ridge / Logistic pipelines -> exact linear SHAP: coef_j * (x_j - mean_j) in the scaled space
  (log-odds for the classifier). This is what ``shap.LinearExplainer`` computes, without its overhead.
* Sequence models (SARIMAX, LSTM) are not explained per feature: SARIMAX is interpretable through
  its seasonal/ARMA components, and for the LSTM we report the SHAP of the best tabular model.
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
