import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from pdm.features import SENSORS_USED, _rolling_slope, last_cycle, rolling_features


def _engines():
    rows = []
    for unit, n, level in [(1, 30, 0.0), (2, 25, 1000.0)]:
        for c in range(1, n + 1):
            rows.append({"unit": unit, "cycle": c, **{s: level + c for s in SENSORS_USED}})
    return pd.DataFrame(rows)


def test_rolling_slope_of_a_line_is_its_slope():
    s = pd.Series(3.0 * np.arange(10) + 7)
    assert _rolling_slope(s, 5).iloc[5:].tolist() == pytest.approx([3.0] * 5)


def test_rolling_features_do_not_mix_engines():
    """Engine 2's first rows must not average in engine 1's values."""
    df = _engines()
    f = rolling_features(df)
    first_of_2 = df.index[(df["unit"] == 2) & (df["cycle"] == 1)][0]
    assert f.loc[first_of_2, "T50_mean20"] == pytest.approx(1001.0)
    assert f.loc[first_of_2, "T50_slope20"] == 0.0


def test_rolling_features_use_only_past_cycles():
    """Changing a future cycle must not change today's features."""
    df = _engines()
    before = rolling_features(df).loc[5].copy()
    df.loc[df["cycle"] > 10, "T50"] = -999.0
    after = rolling_features(df).loc[5]
    pd.testing.assert_series_equal(before, after)


def test_last_cycle_picks_each_engines_final_row():
    df = _engines()
    out = last_cycle(df, rolling_features(df))
    assert out.index.tolist() == [1, 2]
    assert out.loc[1, "cycle"] == 30 and out.loc[2, "cycle"] == 25


def test_group_kfold_never_splits_an_engine():
    df = pd.DataFrame({"unit": np.repeat(np.arange(10), 20)})
    for tr, va in GroupKFold(n_splits=5).split(df, groups=df["unit"]):
        assert not set(df["unit"].iloc[tr]) & set(df["unit"].iloc[va])
