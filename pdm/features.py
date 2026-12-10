"""Turning raw cycles into model inputs.

A single cycle is noisy (see the gray lines in docs/figures). What says
"this engine is wearing out" is the level and the trend over the last few
cycles, so each sensor gets a rolling mean and a rolling slope.

Everything is computed per engine and only from the current and earlier
cycles, which is all a real monitoring system would have.
"""

import numpy as np
import pandas as pd

# Never change in FD001 (see docs/sensors.md)
UNINFORMATIVE = ["T2", "P2", "P15", "epr", "farB", "Nf_dmd", "PCNfR_dmd"]
SENSORS_USED = ["T24", "T30", "T50", "P30", "Nf", "Nc", "Ps30", "phi",
                "NRf", "NRc", "BPR", "htBleed", "W31", "W32"]
WINDOWS = (5, 20)


def _rolling_slope(s: pd.Series, window: int) -> pd.Series:
    """Least-squares slope of the last `window` values (per cycle).

    For evenly spaced x the slope is cov(x, y) / var(x), which rolling means
    give directly: (mean(xy) - mean(x)mean(y)) / (mean(x^2) - mean(x)^2)."""
    x = pd.Series(np.arange(len(s), dtype=float), index=s.index)
    r = dict(window=window, min_periods=2)
    mx, my = x.rolling(**r).mean(), s.rolling(**r).mean()
    mxy, mxx = (x * s).rolling(**r).mean(), (x * x).rolling(**r).mean()
    return ((mxy - mx * my) / (mxx - mx**2)).fillna(0.0)


def raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Just the current cycle's sensor readings."""
    return df[SENSORS_USED].copy()


def rolling_features(df: pd.DataFrame, windows=WINDOWS) -> pd.DataFrame:
    """Current readings, plus per-engine rolling mean and slope of each sensor,
    plus the cycle count (how long the engine has run, known at any time)."""
    df = df.sort_values(["unit", "cycle"])
    parts = [df[["cycle", *SENSORS_USED]]]
    g = df.groupby("unit", sort=False)
    for w in windows:
        means = g[SENSORS_USED].transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
        parts.append(means.add_suffix(f"_mean{w}"))
        slopes = g[SENSORS_USED].transform(lambda s, w=w: _rolling_slope(s, w))
        parts.append(slopes.add_suffix(f"_slope{w}"))
    return pd.concat(parts, axis=1).loc[df.index]


def last_cycle(df: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Each test engine's features at its last recorded cycle: the moment we predict."""
    idx = df.groupby("unit")["cycle"].idxmax()
    out = feats.loc[idx]
    out.index = df.loc[idx, "unit"].to_numpy()
    out.index.name = "unit"
    return out.sort_index()
