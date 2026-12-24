import pandas as pd
import pytest

from src.clustering import run_kmeans
from src.data_loader import generate_sample_customers, load_csv
from src.exceptions import InvalidFeatureError, InvalidKError
from src.exporter import neutralize_csv_cell
from src.preprocessing import prepare_features
from src.profiling import build_cluster_profiles


def test_id_exclusion_and_reproducible_clustering(tmp_path):
    csv_path = generate_sample_customers(tmp_path / "cust.csv", n_rows=80, seed=42)
    df = load_csv(csv_path)
    features = ["recency_days", "purchase_frequency", "average_order_value", "annual_income"]

    X, work, _ = prepare_features(df, features, missing_policy="median", scale_features=True)
    res1 = run_kmeans(X, k=4, random_state=42, n_init=10)
    res2 = run_kmeans(X, k=4, random_state=42, n_init=10)

    assert list(res1["labels"]) == list(res2["labels"])
    assert res1["inertia"] >= 0
    assert res1["silhouette"] is not None

    profiles = build_cluster_profiles(df.loc[work.index], res1["labels"], features)
    assert profiles["count"].sum() == len(work)


def test_invalid_k_and_all_null_feature_rejected():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [None, None, None, None]})
    with pytest.raises(InvalidFeatureError):
        prepare_features(df, ["b"])

    X, _, _ = prepare_features(df, ["a"])
    with pytest.raises(InvalidKError):
        run_kmeans(X, k=10)


def test_csv_formula_injection_neutralized():
    assert neutralize_csv_cell("=SUM(A1:A2)").startswith("'")
    assert neutralize_csv_cell("CUST-0001") == "CUST-0001"