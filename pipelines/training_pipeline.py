"""Daily training pipeline (also triggered by the Drift Agent).

1. Read features from the feature store and build 24h-ahead targets.
2. Chronological train / val / test split (with a 24 h purge between parts).
3. Train every candidate per target, compare with the naive baseline (RMSE, MAE, R2).
4. Pick the best model on validation, refit it on train+val, score it on test.
5. Promote to the registry only if it beats the current champion on test rows the champion
   has never seen.

Run:  python -m pipelines.training_pipeline [--reason drift]
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.base import clone

from agentweather import config
from agentweather.features import add_targets, feature_columns, wind_direction_from_uv
from agentweather.modeling import (
    CLASSIFICATION_TARGETS,
    REGRESSION_TARGETS,
    circular_mae,
    classifiers,
    naive_prediction,
    predict,
    regression_metrics,
    regressors,
    time_split,
)
from agentweather.registry import get_registry
from agentweather.store import get_store

from .common import setup_logging

log = logging.getLogger("training")
MIN_UNSEEN_ROWS = 48


def load_labeled() -> pd.DataFrame:
    df = get_store().read(config.FEATURES_FG)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = add_targets(df)
    target_cols = [c for c in df.columns if c.startswith("target_")]
    return df.dropna(subset=target_cols).reset_index(drop=True)


def should_promote(registry, target, challenger, features, test, y_test, challenger_rmse) -> tuple[bool, str]:
    champion, meta = registry.load_champion(target)
    if champion is None:
        return True, "no champion yet"
    if meta.get("features") != features:
        return True, "feature set changed"
    unseen = test["timestamp"] > pd.Timestamp(meta["trained_until"])
    if unseen.sum() < MIN_UNSEEN_ROWS:
        champ_rmse = meta["test_metrics"]["rmse"]
        better = challenger_rmse < champ_rmse
        return better, f"compared with stored champion test RMSE {champ_rmse:.4f}"
    X, y = test.loc[unseen, features], y_test[unseen]
    champ_rmse = regression_metrics(y, predict(champion, X, target))["rmse"]
    chall_rmse = regression_metrics(y, predict(challenger, X, target))["rmse"]
    why = f"challenger {chall_rmse:.4f} vs champion {champ_rmse:.4f} on {unseen.sum()} unseen rows"
    return chall_rmse < champ_rmse, why


def run(reason: str = "scheduled", force_promote: bool = False) -> dict:
    df = load_labeled()
    features = feature_columns(df)
    split = time_split(df)
    trainval = pd.concat([split.train, split.val])
    trained_until = trainval["timestamp"].max() + pd.Timedelta(hours=config.HORIZON_HOURS)
    log.info("Rows: train %d | val %d | test %d | %d features",
             len(split.train), len(split.val), len(split.test), len(features))

    registry = get_registry()
    report = {"run_at": datetime.now(timezone.utc).isoformat(), "reason": reason,
              "rows": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
              "targets": {}}
    deployed_preds = {}

    for target in REGRESSION_TARGETS + CLASSIFICATION_TARGETS:
        ycol = f"target_{target}"
        candidates = classifiers() if target in CLASSIFICATION_TARGETS else regressors()
        y_train, y_val, y_test = split.train[ycol], split.val[ycol], split.test[ycol]

        scores = {"naive": {"val": regression_metrics(y_val, naive_prediction(split.val, target)),
                            "test": regression_metrics(y_test, naive_prediction(split.test, target))}}
        for name, model in candidates.items():
            model.fit(split.train[features], y_train)
            scores[name] = {
                "val": regression_metrics(y_val, predict(model, split.val[features], target)),
                "test": regression_metrics(y_test, predict(model, split.test[features], target)),
            }
        best = min(candidates, key=lambda n: scores[n]["val"]["rmse"])

        final = clone(candidates[best]).fit(trainval[features], trainval[ycol])
        test_pred = predict(final, split.test[features], target)
        deployed_preds[target] = test_pred
        test_metrics = regression_metrics(y_test, test_pred)

        promote, why = should_promote(registry, target, final, features, split.test, y_test, test_metrics["rmse"])
        promote = promote or force_promote
        version = None
        if promote:
            version = registry.save(target, final, {
                "target": target, "model_type": best, "features": features,
                "trained_until": trained_until.isoformat(), "val_metrics": scores[best]["val"],
                "test_metrics": test_metrics, "naive_test_metrics": scores["naive"]["test"],
                "horizon_hours": config.HORIZON_HOURS, "reason": reason,
            })
        report["targets"][target] = {"scores": scores, "best": best, "deployed_test": test_metrics,
                                     "promoted": promote, "version": version, "decision": why}
        log.info("%-14s best=%-13s test RMSE %.3f (naive %.3f) promoted=%s (%s)", target, best,
                 test_metrics["rmse"], scores["naive"]["test"]["rmse"], promote, why)

    # Wind direction comes from the u/v models.
    pred_dir = wind_direction_from_uv(deployed_preds["wind_u"], deployed_preds["wind_v"])
    naive_dir = split.test["wind_direction"].to_numpy()
    true_dir = split.test["target_wind_direction"].to_numpy()
    report["targets"]["wind_direction"] = {"deployed_test": {"circular_mae_deg": circular_mae(true_dir, pred_dir)},
                                           "naive_test": {"circular_mae_deg": circular_mae(true_dir, naive_dir)}}

    out = config.ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "training_report.json").write_text(json.dumps(report, indent=2, default=_json_default))
    return report


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


if __name__ == "__main__":
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reason", default="scheduled", help="scheduled | drift | manual")
    p.add_argument("--force-promote", action="store_true")
    a = p.parse_args()
    run(a.reason, a.force_promote)
