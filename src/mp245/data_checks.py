
from pathlib import Path
import pandas as pd


DATA_DIR = Path("data/raw")


def check_leaking_column(train, holdout):
    train_only = set(train.columns) - set(holdout.columns)
    train_only.discard("occupancy_pct")

    return {
        "present": bool(train_only),
        "columns": sorted(train_only)
    }


def check_unit_mixup(df):
    column = "distance_to_metro_km"
    summary = df.groupby("location")[column].agg(
        ["min", "median", "max"]
    )

    return {
        "present": bool(summary.loc["Mall", "median"] > 100),
        "column": column,
        "group": "Mall",
        "factor": 1000,
        "summary": summary.to_dict()
    }


def check_sentinel_value(df):
    count = int((df["show_hour"] == 999).sum())

    return {
        "present": count > 0,
        "column": "show_hour",
        "value": 999,
        "count": count
    }


def check_duplicate_rows(df):
    return {
        "present": bool(df.duplicated().sum()),
        "count": int(df.duplicated().sum())
    }


def check_stuck_sensor(df):
    ordered = df.sort_values("date")
    results = {}

    for col in ordered.select_dtypes(include="number").columns:
        groups = ordered[col].ne(ordered[col].shift()).cumsum()

        runs = ordered.groupby(groups).agg(
            value=(col, "first"),
            count=(col, "size"),
            first_date=("date", "first"),
            last_date=("date", "last")
        )

        longest = runs.loc[runs["count"].idxmax()]

        results[col] = {
            "value": float(longest["value"]),
            "count": int(longest["count"]),
            "first_date": str(longest["first_date"]),
            "last_date": str(longest["last_date"])
        }

    return {
        "present": False,
        "runs": results
    }


def check_target_typos(df):
    suspicious = df[df["occupancy_pct"] > 100]

    return {
        "present": not suspicious.empty,
        "count": len(suspicious),
        "values": suspicious["occupancy_pct"].tolist()
    }


def check_spelling_variants(train, later):
    results = {}

    for col in ["language", "location"]:
        train_values = set(train[col].dropna().astype(str))
        later_values = set(later[col].dropna().astype(str))

        results[col] = {
            "present": len(train_values) != len(later_values)
                       or train_values != later_values,
            "train_values": sorted(train_values),
            "later_values": sorted(later_values),
            "true_levels": len(later_values)
        }

    return results


def run_all_checks():
    train = pd.read_csv(DATA_DIR / "train.csv")
    later = pd.read_csv(DATA_DIR / "later.csv")
    holdout = pd.read_csv(DATA_DIR / "holdout_features.csv")

    findings = {
        "leaking_column": check_leaking_column(train, holdout),
        "unit_mixup": check_unit_mixup(train),
        "sentinel_value": check_sentinel_value(train),
        "duplicate_rows": check_duplicate_rows(train),
        "stuck_sensor": check_stuck_sensor(train),
        "target_typos": check_target_typos(train),
        "spelling_variants": check_spelling_variants(train, later)
    }

    for name, result in findings.items():
        print(f"\n{name}:")
        print(result)

    return findings


if __name__ == "__main__":
    run_all_checks()
