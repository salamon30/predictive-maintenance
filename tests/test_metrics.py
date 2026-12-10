import math

import pytest

from pdm.metrics import nasa_score, rmse


def test_rmse():
    assert rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))


def test_nasa_score_punishes_late_more_than_early():
    late = nasa_score([50], [60])   # predicted 10 cycles too late
    early = nasa_score([50], [40])  # 10 cycles too early
    assert late == pytest.approx(math.e - 1)          # exp(10/10) - 1
    assert early == pytest.approx(math.exp(10 / 13) - 1)
    assert late > early
    assert nasa_score([50], [50]) == 0
