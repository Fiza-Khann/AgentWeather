"""Model registry: Hopsworks when configured, otherwise ``models/`` on disk.

A model version is only saved when it is promoted, so the newest version of each model name is
always the champion that the Forecast Agent should use.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

import joblib

from . import config

log = logging.getLogger(__name__)


def model_name(target: str) -> str:
    return f"aw_{target}"


class LocalRegistry:
    def __init__(self, root: Path | None = None):
        self.root = Path(root or config.MODELS_DIR)

    def _versions(self, name: str) -> list[int]:
        d = self.root / name
        return sorted(int(p.name[1:]) for p in d.glob("v*") if p.is_dir()) if d.exists() else []

    def load_champion(self, target: str):
        name = model_name(target)
        versions = self._versions(name)
        if not versions:
            return None, None
        d = self.root / name / f"v{versions[-1]}"
        return joblib.load(d / "model.joblib"), json.loads((d / "meta.json").read_text())

    def save(self, target: str, model, meta: dict) -> int:
        name = model_name(target)
        version = (self._versions(name) or [0])[-1] + 1
        d = self.root / name / f"v{version}"
        d.mkdir(parents=True)
        joblib.dump(model, d / "model.joblib", compress=3)
        (d / "meta.json").write_text(json.dumps({**meta, "version": version}, indent=2, default=str))
        return version


class HopsworksRegistry:
    def __init__(self, project=None):
        if project is None:
            import hopsworks

            kwargs = {"api_key_value": config.HOPSWORKS_API_KEY}
            if config.HOPSWORKS_PROJECT:
                kwargs["project"] = config.HOPSWORKS_PROJECT
            project = hopsworks.login(**kwargs)
        self.mr = project.get_model_registry()

    def load_champion(self, target: str):
        try:
            models = self.mr.get_models(model_name(target))
        except Exception:  # noqa: BLE001 - registry raises when the name does not exist yet
            return None, None
        if not models:
            return None, None
        latest = max(models, key=lambda m: m.version)
        path = Path(latest.download())
        return joblib.load(path / "model.joblib"), json.loads((path / "meta.json").read_text())

    def save(self, target: str, model, meta: dict) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            joblib.dump(model, os.path.join(tmp, "model.joblib"), compress=3)
            Path(tmp, "meta.json").write_text(json.dumps(meta, indent=2, default=str))
            numeric = {k: v for k, v in meta.get("test_metrics", {}).items() if isinstance(v, (int, float))}
            m = self.mr.python.create_model(name=model_name(target), metrics=numeric,
                                            description=f"{meta['model_type']} for {target} (+24h)")
            m.save(tmp)
            return m.version


def get_registry():
    if config.HOPSWORKS_API_KEY:
        return HopsworksRegistry()
    log.warning("HOPSWORKS_API_KEY not set: using local model registry in %s", config.MODELS_DIR)
    return LocalRegistry()
