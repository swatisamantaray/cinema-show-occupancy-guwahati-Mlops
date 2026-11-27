
import numpy as np
import pandas as pd


def calculate_psi(reference, current, bins=10):
    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if reference.empty or current.empty:
        return float("nan")

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(reference.quantile(quantiles).to_numpy())

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]

    ref_pct = ref_counts / len(reference)
    cur_pct = cur_counts / len(current)

    epsilon = 0.0001
    ref_pct = np.where(ref_pct == 0, epsilon, ref_pct)
    cur_pct = np.where(cur_pct == 0, epsilon, cur_pct)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))

    return float(psi)


def calculate_all_psi(reference_df, current_df, feature_columns):
    results = {}

    for column in feature_columns:
        if column in reference_df.columns and column in current_df.columns:
            results[column] = calculate_psi(
                reference_df[column],
                current_df[column]
            )

    return results


def calculate_mae_by_group(actual, predicted, groups):
    data = pd.DataFrame({
        "actual": actual,
        "predicted": predicted,
        "location": groups
    })

    data["absolute_error"] = (
        data["actual"] - data["predicted"]
    ).abs()

    return data.groupby("location")["absolute_error"].mean().to_dict()

from pathlib import Path
import yaml

from mp245.clean import clean


def run_psi_monitoring():
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    train = pd.read_csv(params["data"]["train_path"])
    later = pd.read_csv(params["data"]["later_path"])

    train = clean(train)
    later = clean(later)

    numeric_features = [
        "ticket_price_rs",
        "days_since_release",
        "star_rating",
        "show_hour",
        "screen_seats",
        "distance_to_metro_km"
    ]

    psi_results = calculate_all_psi(
        train,
        later,
        numeric_features
    )

    most_drifted = max(
        psi_results,
        key=lambda feature: psi_results[feature]
    )

    findings_path = Path("reports/findings.yaml")

    with open(findings_path, "r") as file:
        findings = yaml.safe_load(file)

    findings["monitoring"]["psi"] = psi_results
    findings["monitoring"]["most_drifted_feature"] = most_drifted

    with open(findings_path, "w") as file:
        yaml.safe_dump(findings, file, sort_keys=False)

    print("PSI RESULTS:")
    for feature, value in psi_results.items():
        print(f"{feature}: {value:.6f}")

    print("\nMost drifted feature:", most_drifted)


if __name__ == "__main__":
    run_psi_monitoring()
