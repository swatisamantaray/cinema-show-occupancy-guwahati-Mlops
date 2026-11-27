
import pandas as pd
from mp245.clean import clean


def test_clean_removes_duplicates():
    df = pd.DataFrame({
        "location": ["Mall", "Mall"],
        "distance_to_metro_km": [2000, 2000],
        "show_hour": [15, 15],
        "occupancy_pct": [80, 80]
    })

    result = clean(df)

    assert len(result) == 1


def test_clean_fixes_mall_distance():
    df = pd.DataFrame({
        "location": ["Mall"],
        "distance_to_metro_km": [2500],
        "show_hour": [15],
        "occupancy_pct": [80]
    })

    result = clean(df)

    assert result.iloc[0]["distance_to_metro_km"] == 2.5


def test_clean_replaces_sentinel():
    df = pd.DataFrame({
        "location": ["Mall"],
        "distance_to_metro_km": [2500],
        "show_hour": [999],
        "occupancy_pct": [80]
    })

    result = clean(df)

    assert pd.isna(result.iloc[0]["show_hour"])


def test_clean_fixes_target_typo():
    df = pd.DataFrame({
        "location": ["Mall"],
        "distance_to_metro_km": [2500],
        "show_hour": [15],
        "occupancy_pct": [850]
    })

    result = clean(df)

    assert result.iloc[0]["occupancy_pct"] == 85
