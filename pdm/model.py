"""The final model: trained on all FD001 training engines and saved for the
agent and the demo.

  python -m pdm.model

Writes models/fd001_lgbm.txt (the LightGBM booster) and models/fd001_meta.json
(feature names and each sensor's healthy range, used to say how far a
reading has drifted).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from pdm.data import RUL_CAP, add_train_rul, load_split
from pdm.features import SENSORS_USED, rolling_features
from pdm.train import LGBM_PARAMS

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
HEALTHY_CYCLES = 30  # every training engine starts healthy (see the data readme)


@dataclass(eq=False)  # hashable by identity, so explainers can be cached per model
class TrainedModel:
    booster: lgb.Booster
    features: list[str]
    healthy: dict  # sensor -> {"mean": .., "std": ..}
    rul_cap: int

    def predict(self, X: pd.DataFrame):
        return self.booster.predict(X[self.features]).clip(0, None)


def healthy_ranges(train: pd.DataFrame) -> dict:
    """Mean and spread of each sensor over every engine's first cycles,
    when all engines are known to be healthy."""
    early = train[train["cycle"] <= HEALTHY_CYCLES]
    return {s: {"mean": float(early[s].mean()), "std": float(early[s].std())} for s in SENSORS_USED}


def fit(subset: str = "FD001") -> TrainedModel:
    train = add_train_rul(load_split(subset, "train"))
    X = rolling_features(train)
    model = lgb.LGBMRegressor(**LGBM_PARAMS).fit(X, train["RUL"])
    return TrainedModel(model.booster_, list(X.columns), healthy_ranges(train), RUL_CAP)


def save(m: TrainedModel, model_dir: Path = MODEL_DIR, subset: str = "FD001") -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    m.booster.save_model(str(model_dir / f"{subset.lower()}_lgbm.txt"))
    meta = {"features": m.features, "healthy": m.healthy, "rul_cap": m.rul_cap}
    (model_dir / f"{subset.lower()}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def load(model_dir: Path = MODEL_DIR, subset: str = "FD001") -> TrainedModel:
    booster = lgb.Booster(model_file=str(model_dir / f"{subset.lower()}_lgbm.txt"))
    meta = json.loads((model_dir / f"{subset.lower()}_meta.json").read_text())
    return TrainedModel(booster, meta["features"], meta["healthy"], meta["rul_cap"])


if __name__ == "__main__":
    m = fit()
    save(m)
    print(f"Saved {len(m.features)}-feature model to {MODEL_DIR}")
