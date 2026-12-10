import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from pdm.data import COLUMNS, SENSOR_COLS, add_train_rul
from pdm.explain import CAVEAT, explain_sensor_anomaly, sensor_contributions, sensor_of
from pdm.features import last_cycle, rolling_features
from pdm.model import TrainedModel, healthy_ranges


def _fleet(n_units=12, seed=0):
    """Synthetic engines: T50 climbs toward failure, everything else is noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        life = int(rng.integers(120, 200))
        for c in range(1, life + 1):
            r = {"unit": u, "cycle": c, "setting1": 0.0, "setting2": 0.0, "setting3": 100.0}
            r.update({s: 100.0 + rng.normal(0, 1) for s in SENSOR_COLS})
            r["T50"] = 1400 + 30 * (c / life) ** 3 + rng.normal(0, 1)
            rows.append(r)
    return pd.DataFrame(rows)[COLUMNS]


@pytest.fixture(scope="module")
def model_and_data():
    train = add_train_rul(_fleet())
    X = rolling_features(train)
    reg = lgb.LGBMRegressor(n_estimators=60, verbose=-1, random_state=0).fit(X, train["RUL"])
    return TrainedModel(reg.booster_, list(X.columns), healthy_ranges(train), 125), train


def test_sensor_of_maps_features_to_sensors():
    assert sensor_of("T50") == "T50"
    assert sensor_of("T50_mean5") == "T50" and sensor_of("Ps30_slope20") == "Ps30"
    assert sensor_of("cycle") is None


def test_contributions_add_up_to_the_prediction(model_and_data):
    model, train = model_and_data
    X = last_cycle(train, rolling_features(train))
    contrib, base = sensor_contributions(model, X)
    pred = model.booster.predict(X[model.features])
    assert np.allclose(base + contrib.sum(axis=1).to_numpy(), pred, atol=1e-6)


def test_explanation_names_the_drifting_sensor(model_and_data):
    model, train = model_and_data
    engine = train[train["unit"] == 1].drop(columns="RUL")
    engine = engine[engine["cycle"] <= engine["cycle"].max() - 5]  # 5 cycles before failure
    out = explain_sensor_anomaly(model, engine)
    assert out["unit"] == 1 and out["predicted_rul_cycles"] < 60
    top = out["top_sensors_lowering_rul"][0]
    assert top["sensor"] == "T50"
    assert top["rul_effect_cycles"] < 0 and top["drift_in_healthy_std"] > 2
    assert out["caveat"] == CAVEAT


def test_explanation_rejects_more_than_one_engine(model_and_data):
    model, train = model_and_data
    with pytest.raises(ValueError, match="exactly one engine"):
        explain_sensor_anomaly(model, train[train["unit"] <= 2])
