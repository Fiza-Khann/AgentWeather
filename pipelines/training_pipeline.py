"""Daily training pipeline (also triggered by the Drift Agent).

1. Read features from the feature store and build 24h-ahead targets.
2. Chronological train / val / test split (with a 24 h purge between parts).
3. Per target: fit every candidate (statistical, classical ML, deep learning) on train and compare
   them with the naive baseline on validation and test (RMSE, MAE, R2).
4. Refit the best validation model on train+val and score it on test.
5. Explain the best tabular model with SHAP.
6. Promote to the registry only if it beats the current champion on test rows the champion
   has never seen.

Run:  python -m pipelines.training_pipeline [--reason drift] [--skip lstm,sarimax]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from agentweather import config
from agentweather.drift import build_reference, calibrate_thresholds
from agentweather.explain import global_importance, plot_importance
from agentweather.features import add_targets, feature_columns, wind_direction_from_uv
from agentweather.modeling import (
    CLASSIFICATION_TARGETS,
    MODEL_FORMAT,
    REGRESSION_TARGETS,
    TabularForecaster,
    candidates,
    circular_mae,
    naive_prediction,
    regression_metrics,
    time_split,
)
from agentweather.registry import get_registry
from agentweather.store import get_store

from .common import setup_logging

log = logging.getLogger("training")
MIN_UNSEEN_ROWS = 48
SHAP_ROWS = 500
REPORT_DIR = config.ROOT / "reports"


def load_labeled() -> pd.DataFrame:
    df = get_store().read(config.FEATURES_FG)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    df = add_targets(df)
    target_cols = [c for c in df.columns if c.startswith("target_")]
    return df.dropna(subset=target_cols).sort_values("timestamp").reset_index(drop=True)


def should_promote(registry, target, challenger_pred, df, test_mask, champion_kwargs) -> tuple[bool, str]:
    champion, meta = registry.load_champion(target)
    if champion is None:
        return True, "no champion yet"
    if meta.get("format") != MODEL_FORMAT:
        return True, "champion uses an older model format"
    if meta.get("features") != champion_kwargs["features"]:
        return True, "feature set changed"
    y = df[f"target_{target}"].to_numpy()
    unseen = test_mask & (df["timestamp"] > pd.Timestamp(meta["trained_until"])).to_numpy()
    if unseen.sum() < MIN_UNSEEN_ROWS:
        champ_rmse = meta["test_metrics"]["rmse"]
        chall_rmse = regression_metrics(y[test_mask], challenger_pred[test_mask])["rmse"]
        return chall_rmse < champ_rmse, f"challenger {chall_rmse:.4f} vs stored champion test RMSE {champ_rmse:.4f}"
    champ_rmse = regression_metrics(y[unseen], champion.predict(df, target)[unseen])["rmse"]
    chall_rmse = regression_metrics(y[unseen], challenger_pred[unseen])["rmse"]
    why = f"challenger {chall_rmse:.4f} vs champion {champ_rmse:.4f} on {unseen.sum()} unseen rows"
    return chall_rmse < champ_rmse, why


def run(reason: str = "scheduled", force_promote: bool = False, skip: tuple[str, ...] = ()) -> dict:
    df = load_labeled()
    features = feature_columns(df)
    split = time_split(df)
    ts = df["timestamp"]
    val_mask = ts.isin(split.val["timestamp"]).to_numpy()
    test_mask = ts.isin(split.test["timestamp"]).to_numpy()
    fit_train = df[ts <= split.train["timestamp"].max()]
    fit_trainval = df[ts <= split.val["timestamp"].max()]
    trained_until = fit_trainval["timestamp"].max() + pd.Timedelta(hours=config.HORIZON_HOURS)
    log.info("Rows: train %d | val %d | test %d | %d features",
             len(split.train), len(split.val), len(split.test), len(features))

    registry = get_registry()
    (REPORT_DIR / "shap").mkdir(parents=True, exist_ok=True)
    report = {"run_at": datetime.now(timezone.utc).isoformat(), "reason": reason,
              "rows": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
              "period": {"train": [str(split.train.timestamp.min()), str(split.train.timestamp.max())],
                         "val": [str(split.val.timestamp.min()), str(split.val.timestamp.max())],
                         "test": [str(split.test.timestamp.min()), str(split.test.timestamp.max())]},
              "targets": {}}
    deployed_preds = {}
    background = split.train[features].sample(min(200, len(split.train)), random_state=0)
    shap_rows = split.test[features].sample(min(SHAP_ROWS, len(split.test)), random_state=0)

    for target in REGRESSION_TARGETS + CLASSIFICATION_TARGETS:
        y = df[f"target_{target}"].to_numpy()
        naive = naive_prediction(df, target)
        scores = {"naive": {"family": "baseline",
                            "val": regression_metrics(y[val_mask], naive[val_mask]),
                            "test": regression_metrics(y[test_mask], naive[test_mask])}}
        fitted = {}
        factories = {k: v for k, v in candidates(target).items() if k not in skip}
        for name, factory in factories.items():
            t0 = time.perf_counter()
            model = factory().fit(fit_train, features, target)
            pred = model.predict(df, target)
            fitted[name] = model
            scores[name] = {"family": model.family, "fit_seconds": round(time.perf_counter() - t0, 1),
                            "val": regression_metrics(y[val_mask], pred[val_mask]),
                            "test": regression_metrics(y[test_mask], pred[test_mask])}
            log.info("  %-14s %-16s val RMSE %.4f  test RMSE %.4f", target, name,
                     scores[name]["val"]["rmse"], scores[name]["test"]["rmse"])

        best = min(factories, key=lambda n: scores[n]["val"]["rmse"])
        final = factories[best]().fit(fit_trainval, features, target)
        final_pred = final.predict(df, target)
        deployed_preds[target] = final_pred
        test_metrics = regression_metrics(y[test_mask], final_pred[test_mask])

        # SHAP for the deployed model if it is tabular, otherwise for the best tabular candidate
        tabular = [n for n in fitted if isinstance(fitted[n], TabularForecaster)]
        if isinstance(final, TabularForecaster):
            explained = best
        else:
            explained = min(tabular, key=lambda n: scores[n]["val"]["rmse"])
        explainer_model = final if explained == best else fitted[explained]
        importance = global_importance(explainer_model, shap_rows, background)
        plot_importance(importance, f"{target}: {explained} (SHAP, test sample)", REPORT_DIR / "shap" / f"{target}.png")

        meta = {"target": target, "model_type": best, "family": final.family, "features": features,
                "format": MODEL_FORMAT, "trained_until": trained_until.isoformat(),
                "val_metrics": scores[best]["val"], "test_metrics": test_metrics,
                "naive_test_metrics": scores["naive"]["test"], "horizon_hours": config.HORIZON_HOURS,
                "reason": reason, "shap_model": explained, "shap_importance": importance}
        promote, why = should_promote(registry, target, final_pred, df, test_mask, meta)
        promote = promote or force_promote
        version = registry.save(target, final, meta) if promote else None

        report["targets"][target] = {"scores": scores, "best": best, "deployed_test": test_metrics,
                                     "promoted": promote, "version": version, "decision": why,
                                     "shap_model": explained, "shap_importance": importance}
        log.info("%-14s best=%-16s test RMSE %.4f (naive %.4f) promoted=%s (%s)", target, best,
                 test_metrics["rmse"], scores["naive"]["test"]["rmse"], promote, why)

    # Wind direction comes from the u/v models.
    pred_dir = wind_direction_from_uv(deployed_preds["wind_u"], deployed_preds["wind_v"])[test_mask]
    true_dir = df["target_wind_direction"].to_numpy()[test_mask]
    naive_dir = df["wind_direction"].to_numpy()[test_mask]
    report["targets"]["wind_direction"] = {"deployed_test": {"circular_mae_deg": circular_mae(true_dir, pred_dir)},
                                           "naive_test": {"circular_mae_deg": circular_mae(true_dir, naive_dir)}}

    # Data-drift reference for the Drift Agent: same-month distributions of the training data.
    reference = drift_reference(fit_trainval)
    registry.save("drift_reference", reference, {
        "target": "drift_reference", "model_type": "drift_reference", "family": "reference",
        "trained_until": trained_until.isoformat(), "test_metrics": {}, "format": MODEL_FORMAT})
    report["drift_thresholds"] = {m: r["thresholds"] for m, r in reference.items()}

    (REPORT_DIR / "training_report.json").write_text(json.dumps(report, indent=2, default=_json_default))
    return report


def drift_reference(frame: pd.DataFrame) -> dict:
    """Same-month distributions per metric plus PSI thresholds calibrated on the frame's own 7-day windows."""
    local = frame["timestamp"].dt.tz_convert(config.LOCAL_TIMEZONE)
    reference = {}
    for m in ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]:
        ref = build_reference(frame[m], local)
        ref["thresholds"] = calibrate_thresholds(frame[m], local, ref)
        reference[m] = ref
    return reference


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


if __name__ == "__main__":
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reason", default="scheduled", help="scheduled | drift | manual")
    p.add_argument("--force-promote", action="store_true")
    p.add_argument("--skip", default="", help="comma-separated candidate names to skip, e.g. lstm,sarimax")
    a = p.parse_args()
    run(a.reason, a.force_promote, tuple(s for s in a.skip.split(",") if s))
