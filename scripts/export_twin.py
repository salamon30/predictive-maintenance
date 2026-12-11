"""Exports one test engine's whole recorded life for the portfolio's 3D digital twin.

For every cycle of test engine 34 (never seen in training): the model's predicted remaining
life, NASA's true remaining life, each sensor's smoothed drift from its healthy range (in healthy
standard deviations), and the SHAP contribution per sensor. The animation only plays these numbers.

  PYTHONPATH=. python scripts/export_twin.py [unit] [out.json]
"""

import json
import sys
from pathlib import Path

from pdm.data import SENSORS, load_split, load_test_rul
from pdm.explain import sensor_contributions
from pdm.features import SENSORS_USED, rolling_features
from pdm.model import load
from pdm.tickets import priority_for

ROOT = Path(__file__).resolve().parent.parent


def main(unit: int = 34, out: Path = ROOT / "docs" / "twin_engine.json") -> None:
    model = load()
    test = load_split("FD001", "test")
    engine = test[test["unit"] == unit].sort_values("cycle").reset_index(drop=True)
    true_final = float(load_test_rul("FD001").loc[unit])
    feats = rolling_features(engine)
    pred = model.predict(feats)
    contrib, base = sensor_contributions(model, feats)
    last = int(engine["cycle"].iloc[-1])
    desc = {s: (d, u) for s, d, u in SENSORS}

    cycles = []
    for i, row in engine.iterrows():
        drift = {}
        for s in SENSORS_USED:
            h = model.healthy[s]
            drift[s] = round((float(feats[f"{s}_mean5"].iloc[i]) - h["mean"]) / h["std"], 2) if h["std"] else 0.0
        cycles.append({
            "cycle": int(row["cycle"]),
            "pred": round(float(pred[i]), 1),
            "true": round(min(true_final + last - int(row["cycle"]), model.rul_cap), 1),
            "drift": drift,
            "shap": {s: round(float(contrib[s].iloc[i]), 2) for s in SENSORS_USED},
        })

    data = {
        "source": "NASA C-MAPSS FD001, test engine (not used in training); model: LightGBM on rolling sensor "
                  "features; SHAP: TreeExplainer summed per sensor",
        "unit": unit,
        "rul_cap": model.rul_cap,
        "fleet_average": round(base, 1),
        "true_rul_at_last_cycle": true_final,
        "final_priority": priority_for(cycles[-1]["pred"]),
        "sensors": {s: {"description": desc[s][0], "unit": desc[s][1]} for s in SENSORS_USED},
        "cycles": cycles,
    }
    out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"engine {unit}: {len(cycles)} cycles, final predicted RUL {cycles[-1]['pred']} "
          f"(true {true_final}), {out.stat().st_size // 1024} KB -> {out}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 34,
         Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "twin_engine.json")
