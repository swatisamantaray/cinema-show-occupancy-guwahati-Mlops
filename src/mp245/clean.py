
import pandas as pd


def clean(df):
    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Fix Mall distance unit conversion
    df["distance_to_metro_km"] = df["distance_to_metro_km"].astype(float)
    mall_mask = df["location"].eq("Mall")
    df.loc[mall_mask, "distance_to_metro_km"] /= 1000

    # Replace sentinel values
    df.loc[df["show_hour"] == 999, "show_hour"] = float("nan")

    # Fix target typos
    typo_mask = df["occupancy_pct"] > 100
    df.loc[typo_mask, "occupancy_pct"] /= 10

    return df
