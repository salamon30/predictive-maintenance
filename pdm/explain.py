"""Which sensors drive a prediction: the bridge from the model to the agent.

SHAP splits one prediction into a contribution per input feature: starting
from the average prediction, each feature pushes the predicted RUL up or
down, and the pushes add up exactly to the prediction. Each sensor feeds the
model through several features (current value, rolling mean, rolling
slope), so they are summed per sensor.

What this does NOT say: SHAP explains the model, not the engine. "T50 lowers
the predicted RUL by 12 cycles" means the model relies on T50's drift, not
that T50 caused the fault. The output says so, and the agent must keep that
distinction when it writes a report.

  python -m pdm.explain            # global sensor importance figure
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from pdm.data import SENSORS, load_split
from pdm.features import SENSORS_USED, last_cycle, rolling_features
from pdm.model import TrainedModel, load

ROOT = Path(__file__).resolve().parent.parent
DESCRIPTION = {s: (d, u) for s, d, u in SENSORS}

CAVEAT = (
    "Contributions explain the model's prediction, not the physical root cause: "
    "a sensor listed here is one the model relies on, not proof that it caused the fault."
)


def sensor_of(feature: str) -> str | None:
    base = feature.split("_mean")[0].split("_slope")[0]
    return base if base in SENSORS_USED else None


@lru_cache(maxsize=4)
def _explainer(model: TrainedModel) -> shap.TreeExplainer:
    return shap.TreeExplainer(model.booster)


def sensor_contributions(model: TrainedModel, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """SHAP values summed per sensor (rows = X's rows), plus the base value.

    "cycle" (how long the engine has run) is kept as its own column."""
    explainer = _explainer(model)
    values = explainer.shap_values(X[model.features])
    per_feature = pd.DataFrame(values, columns=model.features, index=X.index)
    groups = {f: (sensor_of(f) or f) for f in model.features}
    per_sensor = per_feature.T.groupby(groups).sum().T
    return per_sensor, float(np.ravel(explainer.expected_value)[0])


def explain_sensor_anomaly(model: TrainedModel, engine_history: pd.DataFrame, top_k: int = 3) -> dict:
    """Explains the RUL prediction for one engine at its latest cycle.

    engine_history: all cycles recorded so far for ONE engine (unit, cycle,
    settings, sensors). Returns plain numbers and text an agent can quote."""
    if engine_history["unit"].nunique() != 1:
        raise ValueError("engine_history must contain exactly one engine")
    feats = rolling_features(engine_history)
    x = last_cycle(engine_history, feats)
    rul = float(model.predict(x)[0])
    contrib, base = sensor_contributions(model, x)
    row = contrib.iloc[0]

    latest = engine_history.sort_values("cycle").iloc[-1]
    drivers = []
    for name, value in row.drop("cycle", errors="ignore").sort_values().items():
        if len(drivers) == top_k or value >= 0:
            break  # only sensors that pull the predicted life DOWN
        h = model.healthy[name]
        recent = float(x[f"{name}_mean5"].iloc[0])
        desc, unit = DESCRIPTION[name]
        drivers.append({
            "sensor": name,
            "description": desc,
            "unit": unit,
            "rul_effect_cycles": round(float(value), 1),
            "recent_mean": round(recent, 4),
            "healthy_mean": round(h["mean"], 4),
            "drift_in_healthy_std": round((recent - h["mean"]) / h["std"], 1) if h["std"] else None,
            "trend_per_cycle_last20": round(float(x[f"{name}_slope20"].iloc[0]), 5),
        })

    return {
        "unit": int(latest["unit"]),
        "cycles_run": int(latest["cycle"]),
        "predicted_rul_cycles": round(rul, 1),
        "rul_cap": model.rul_cap,
        "fleet_average_prediction": round(base, 1),
        "age_effect_cycles": round(float(row.get("cycle", 0.0)), 1),
        "top_sensors_lowering_rul": drivers,
        "caveat": CAVEAT,
    }


def global_importance(model: TrainedModel, X: pd.DataFrame) -> pd.Series:
    contrib, _ = sensor_contributions(model, X)
    return contrib.abs().mean().sort_values(ascending=False)


def plot_global(imp: pd.Series, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 5.4), dpi=150)
    ax.barh(imp.index, imp.values, color="#257de0", height=0.62)
    ax.set_xlabel("mean |SHAP| over the test engines (cycles of predicted RUL)", color="#666666", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#e6e6e6")
    ax.tick_params(colors="#666666", labelsize=9)
    ax.tick_params(axis="y", colors="#191919")
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("Which sensors the model relies on (FD001 test set)",
                 x=0.02, ha="left", fontsize=12, color="#191919", fontweight="bold")
    ax.set_title("SHAP values summed over each sensor's current value, rolling mean and slope",
                 loc="left", fontsize=9.5, color="#666666")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    model = load()
    test = load_split("FD001", "test")
    X = last_cycle(test, rolling_features(test))
    imp = global_importance(model, X)
    plot_global(imp, ROOT / "docs" / "figures" / "shap_sensors.png")
    print(imp.round(2).to_string())


if __name__ == "__main__":
    main()
