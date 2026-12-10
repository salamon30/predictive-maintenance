"""Baselines vs. gradient boosting on FD001, with leakage-free validation.

  python -m pdm.train

Writes results/fd001.json and docs/figures/test_predictions.png.

Validation: GroupKFold over engines, so every row of an engine is in the
same fold. A plain shuffled KFold puts cycle 50 of an engine in training and
cycle 51 in validation; the model then recognises the engine instead of
learning wear, and the score looks better than it will be on new engines.
Both are run so the difference is measured, not just claimed.

Test: the official test set, one prediction per engine at its last recorded
cycle, scored against NASA's true RUL. Most published FD001 results cap the
true test RUL at 125 like the training target; both capped and uncapped
RMSE are reported.
"""

import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from pdm.data import RUL_CAP, add_train_rul, load_split, load_test_rul  # noqa: E402
from pdm.features import last_cycle, raw_features, rolling_features  # noqa: E402
from pdm.metrics import nasa_score, rmse  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 0

LGBM_PARAMS = dict(
    n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1,
)


def make_model(name: str):
    if name == "mean":
        return DummyRegressor(strategy="mean")
    if name.startswith("linear"):
        return make_pipeline(StandardScaler(), LinearRegression())
    if name.startswith("lgbm"):
        return lgb.LGBMRegressor(**LGBM_PARAMS)
    raise ValueError(name)


# (model name, feature set, description for the results table)
EXPERIMENTS = [
    ("mean", "raw", "Predict the average remaining life"),
    ("linear_raw", "raw", "Linear regression, current sensor readings"),
    ("lgbm_raw", "raw", "LightGBM, current sensor readings"),
    ("lgbm_rolling", "rolling", "LightGBM, + rolling mean and slope per sensor"),
]


def cross_validate(name, X, y, groups=None, n_splits=5) -> float:
    """RMSE over all held-out rows. Grouped by engine unless groups is None."""
    if groups is not None:
        splits = GroupKFold(n_splits=n_splits).split(X, y, groups)
    else:
        splits = KFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(X)
    pred = np.empty(len(y))
    for tr, va in splits:
        m = make_model(name).fit(X.iloc[tr], y.iloc[tr])
        pred[va] = m.predict(X.iloc[va])
    return rmse(y, pred)


def main(subset: str = "FD001") -> dict:
    train = add_train_rul(load_split(subset, "train"))  # RUL capped at 125
    test = load_split(subset, "test")
    true_rul = load_test_rul(subset)
    y, groups = train["RUL"], train["unit"]

    feature_sets = {
        "raw": (raw_features(train), raw_features(test)),
        "rolling": (rolling_features(train), rolling_features(test)),
    }

    results = {"subset": subset, "rul_cap": RUL_CAP, "lgbm_params": LGBM_PARAMS, "models": []}
    test_preds = {}
    for name, fs, desc in EXPERIMENTS:
        X_tr, X_te = feature_sets[fs]
        cv = cross_validate(name, X_tr, y, groups)
        model = make_model(name).fit(X_tr, y)
        pred = np.clip(model.predict(last_cycle(test, X_te)), 0, None)
        test_preds[name] = pred
        capped = true_rul.clip(upper=RUL_CAP)
        row = {
            "model": name,
            "description": desc,
            "n_features": X_tr.shape[1],
            "cv_rmse_grouped": round(cv, 2),
            "test_rmse": round(rmse(capped, pred), 2),
            "test_rmse_uncapped": round(rmse(true_rul, pred), 2),
            "test_nasa_score": round(nasa_score(capped, pred), 1),
        }
        results["models"].append(row)
        print(f"{name:14s} CV {row['cv_rmse_grouped']:6.2f}  test RMSE {row['test_rmse']:6.2f}  "
              f"(uncapped {row['test_rmse_uncapped']:6.2f})  NASA {row['test_nasa_score']:9.1f}")

    # The leakage check: same model and features, rows shuffled across engines
    X_tr = feature_sets["rolling"][0]
    leaky = cross_validate("lgbm_rolling", X_tr, y, groups=None)
    grouped = next(r for r in results["models"] if r["model"] == "lgbm_rolling")
    results["leakage_check"] = {
        "model": "lgbm_rolling",
        "cv_rmse_shuffled_rows": round(leaky, 2),
        "cv_rmse_grouped_by_engine": grouped["cv_rmse_grouped"],
        "test_rmse": grouped["test_rmse"],
    }
    print(f"leakage check: shuffled-row CV {leaky:.2f} vs grouped CV {grouped['cv_rmse_grouped']:.2f} "
          f"vs test {grouped['test_rmse']:.2f}")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{subset.lower()}.json").write_text(json.dumps(results, indent=2) + "\n")
    plot_test_predictions(true_rul.clip(upper=RUL_CAP).to_numpy(), test_preds,
                          ROOT / "docs" / "figures" / "test_predictions.png")
    return results


def plot_test_predictions(y_true, preds: dict, path: Path) -> None:
    """Test engines sorted by true RUL; baseline and best model against the truth."""
    order = np.argsort(y_true)
    x = np.arange(len(y_true))
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=150)
    ax.plot(x, y_true[order], color="#191919", linewidth=2, label="True RUL (capped at 125)")
    ax.scatter(x, preds["linear_raw"][order], s=14, color="#f47230",
               label="Linear regression, current readings", zorder=3, edgecolor="white", linewidth=0.5)
    ax.scatter(x, preds["lgbm_rolling"][order], s=14, color="#257de0", label="LightGBM, rolling features",
               zorder=4, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("100 test engines, sorted by true remaining life", color="#666666", fontsize=9)
    ax.set_ylabel("remaining useful life (cycles)", color="#666666", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#e6e6e6")
    ax.tick_params(colors="#666666", labelsize=9)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Predicted vs. true remaining life on the FD001 test set",
                 x=0.02, ha="left", fontsize=12, color="#191919", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
