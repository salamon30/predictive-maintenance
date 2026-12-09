import pandas as pd
import pytest

from pdm.data import SENSOR_COLS
from pdm.explore import sensor_table


def test_constant_and_two_valued_sensors_are_flagged():
    n = 50
    df = pd.DataFrame({s: [1.0] * n for s in SENSOR_COLS})
    df["T50"] = range(n)  # drifts with life
    df["P15"] = [0.0, 1.0] * (n // 2)  # two values only, like FD001
    df["RUL"] = list(range(n))[::-1]
    t = sensor_table(df).set_index("sensor")
    assert bool(t.loc["T2", "constant"]) and bool(t.loc["P15", "constant"])
    assert not t.loc["T50", "constant"]
    assert t.loc["T50", "spearman_rul"] == pytest.approx(-1.0)
