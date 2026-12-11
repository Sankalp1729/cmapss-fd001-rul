import numpy as np
import pytest

from train import nasa_penalties, summary


def test_phm08_is_zero_at_exact_forecast_and_penalizes_late_replacement_more():
    values = nasa_penalties([50, 50, 50], [40, 50, 60])
    assert values == pytest.approx([np.expm1(10 / 13), 0, np.expm1(1)])
    assert values[0] < values[2]
    assert summary([50, 50], [37, 60])["nasa_phm08_score"] == pytest.approx(2 * np.expm1(1))


def test_phm08_refuses_unaligned_predictions():
    with pytest.raises(ValueError):
        nasa_penalties([1, 2], [1])
