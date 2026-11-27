
import pandas as pd

from mp245.monitor import (
    calculate_psi,
    calculate_all_psi,
    calculate_mae_by_group
)


def test_psi_same_distribution():
    reference = [10, 20, 30, 40, 50, 60]
    current = [10, 20, 30, 40, 50, 60]

    result = calculate_psi(reference, current)

    assert result == 0.0


def test_psi_detects_distribution_shift():
    reference = [10, 20, 30, 40, 50, 60]
    current = [100, 110, 120, 130, 140, 150]

    result = calculate_psi(reference, current)

    assert result > 0


def test_calculate_all_psi():
    reference = pd.DataFrame({
        "ticket_price_rs": [100, 150, 200, 250, 300],
        "star_rating": [2, 3, 3, 4, 5]
    })

    current = pd.DataFrame({
        "ticket_price_rs": [120, 170, 220, 270, 320],
        "star_rating": [2, 3, 3, 4, 5]
    })

    result = calculate_all_psi(
        reference,
        current,
        ["ticket_price_rs", "star_rating"]
    )

    assert "ticket_price_rs" in result
    assert "star_rating" in result


def test_mae_by_group():
    actual = [80, 70, 90, 60]
    predicted = [75, 70, 80, 50]
    groups = ["Mall", "Mall", "Highway", "Highway"]

    result = calculate_mae_by_group(actual, predicted, groups)

    assert result["Mall"] == 2.5
    assert result["Highway"] == 10.0
