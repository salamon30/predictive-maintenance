"""Error measures used on C-MAPSS."""

import numpy as np


def rmse(y_true, y_pred) -> float:
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sqrt(np.mean(d**2)))


def nasa_score(y_true, y_pred) -> float:
    """PHM08 challenge score, eq. 11 in Saxena et al. (2008). Lower is better.

    d = predicted RUL - true RUL. Predicting failure too late (d > 0) is
    worse than too early, so late errors grow as exp(d/10) and early ones
    as exp(-d/13). A sum over engines, so it depends on how many there are."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))
