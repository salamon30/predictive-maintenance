"""The "fleet" the agent monitors: the 100 FD001 test engines, each observed
up to some cycle before failure. This plays the role of live telemetry."""

from functools import cached_property

import pandas as pd

from pdm.data import load_split
from pdm.explain import explain_sensor_anomaly
from pdm.features import last_cycle, rolling_features
from pdm.model import TrainedModel


class Fleet:
    def __init__(self, model: TrainedModel, telemetry: pd.DataFrame):
        self.model = model
        self.telemetry = telemetry

    @classmethod
    def from_test_set(cls, model: TrainedModel, subset: str = "FD001") -> "Fleet":
        return cls(model, load_split(subset, "test"))

    @property
    def units(self) -> list[int]:
        return sorted(self.telemetry["unit"].unique().tolist())

    def history(self, unit: int) -> pd.DataFrame:
        h = self.telemetry[self.telemetry["unit"] == unit]
        if h.empty:
            raise KeyError(f"Unknown engine {unit}. Known engines: {self.units[0]} to {self.units[-1]}.")
        return h.sort_values("cycle")

    @cached_property
    def predictions(self) -> pd.DataFrame:
        X = last_cycle(self.telemetry, rolling_features(self.telemetry))
        cycles = self.telemetry.groupby("unit")["cycle"].max()
        return pd.DataFrame({"cycles_run": cycles, "predicted_rul": self.model.predict(X).round(1)})

    def at_risk(self, n: int = 5) -> list[dict]:
        top = self.predictions.sort_values("predicted_rul").head(n)
        return [{"unit": int(u), "cycles_run": int(r.cycles_run), "predicted_rul_cycles": float(r.predicted_rul)}
                for u, r in top.iterrows()]

    def status(self, unit: int) -> dict:
        return explain_sensor_anomaly(self.model, self.history(unit))
