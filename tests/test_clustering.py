import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from clustering import (
    FEATURES,
    find_best_k,
    label_segments,
    segment_customers,
)


def make_rfm_data(n=20):
    """Create valid synthetic RFM data for clustering tests."""
    rng = np.random.default_rng(42)

    return pd.DataFrame(
        {
            "Recency": rng.integers(1, 100, n),
            "Frequency": rng.integers(1, 50, n),
            "Monetary": rng.uniform(10, 1000, n),
            "Return_Rate": rng.uniform(0, 0.5, n),
        },
        index=[f"customer_{i}" for i in range(n)],
    )


def make_cluster_summary():
    """Create clusters with clearly different business performance."""
    return pd.DataFrame(
        {
            "Customers": [10, 12, 8, 15],
            "Avg_Recency": [5, 20, 40, 80],
            "Avg_Frequency": [50, 35, 20, 5],
            "Avg_Monetary": [1000, 700, 300, 50],
            "Avg_Return_Rate": [0, 0, 0, 10],
        },
        index=pd.Index([0, 1, 2, 3], name="Cluster"),
    )


# -------------------------
# find_best_k
# -------------------------

def test_find_best_k_returns_expected_structure():
    data, _ = make_blobs(
        n_samples=60,
        centers=3,
        n_features=4,
        random_state=42,
    )
    scaled_df = pd.DataFrame(data, columns=FEATURES)

    result = find_best_k(scaled_df, k_range=range(2, 5))

    assert result["k_range"] == [2, 3, 4]
    assert len(result["inertia"]) == 3
    assert len(result["silhouette"]) == 3


def test_find_best_k_returns_finite_scores():
    data, _ = make_blobs(
        n_samples=60,
        centers=3,
        n_features=4,
        random_state=42,
    )
    scaled_df = pd.DataFrame(data, columns=FEATURES)

    result = find_best_k(scaled_df, k_range=range(2, 5))

    assert all(np.isfinite(value) for value in result["inertia"])
    assert all(np.isfinite(value) for value in result["silhouette"])
    assert all(value >= 0 for value in result["inertia"])
    assert all(-1 <= value <= 1 for value in result["silhouette"])


# -------------------------
# segment_customers
# -------------------------

def test_segment_customers_adds_cluster_column():
    data = make_rfm_data()

    result = segment_customers(data, k=4)

    assert "Cluster" in result.columns
    assert len(result) == len(data)
    assert result["Cluster"].nunique() == 4


def test_segment_customers_preserves_original_features():
    data = make_rfm_data()

    result = segment_customers(data, k=4)

    pd.testing.assert_frame_equal(
        result[FEATURES],
        data[FEATURES],
    )


def test_segment_customers_does_not_modify_original_dataframe():
    data = make_rfm_data()
    original = data.copy(deep=True)

    segment_customers(data, k=4)

    pd.testing.assert_frame_equal(data, original)


def test_segment_customers_preserves_index():
    data = make_rfm_data()

    result = segment_customers(data, k=4)

    assert result.index.equals(data.index)


def test_segment_customers_with_invalid_k_raises_error():
    data = make_rfm_data(n=5)

    with pytest.raises(ValueError):
        segment_customers(data, k=6)


# -------------------------
# label_segments
# -------------------------

def test_label_segments_returns_empty_dict_for_empty_summary():
    summary = pd.DataFrame(
        columns=[
            "Avg_Recency",
            "Avg_Frequency",
            "Avg_Monetary",
            "Avg_Return_Rate",
        ]
    )

    assert label_segments(summary) == {}


def test_label_segments_assigns_best_cluster_champions():
    summary = make_cluster_summary()

    result = label_segments(summary)

    assert result[0] == "Champions"


def test_label_segments_assigns_expected_ranked_names():
    summary = make_cluster_summary()

    result = label_segments(summary)

    assert result[0] == "Champions"
    assert result[1] == "Potential Loyalists"
    assert result[2] == "At Risk"
    assert result[3] == "Lost (High Returns)"


def test_label_segments_marks_high_return_cluster():
    summary = make_cluster_summary()

    result = label_segments(summary)

    assert "(High Returns)" in result[3]


def test_label_segments_does_not_mark_normal_return_clusters():
    summary = make_cluster_summary()

    result = label_segments(summary)

    assert "(High Returns)" not in result[0]
    assert "(High Returns)" not in result[1]
    assert "(High Returns)" not in result[2]


def _ranked_summary(n):
    """n clusters where cluster 0 is best and cluster n-1 is worst."""
    return pd.DataFrame(
        {
            "Avg_Recency": [10 * (i + 1) for i in range(n)],
            "Avg_Frequency": [10 * (n - i) for i in range(n)],
            "Avg_Monetary": [100 * (n - i) for i in range(n)],
            "Avg_Return_Rate": [0.0] * n,
        },
        index=pd.Index(range(n), name="Cluster"),
    )


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_label_segments_spans_best_to_worst_with_unique_names(n):
    result = label_segments(_ranked_summary(n))

    assert result[0] == "Champions"
    assert len(set(result.values())) == n
    if n > 1:
        assert result[n - 1] == "Lost"


def test_label_segments_uses_every_name_in_order_for_six_clusters():
    result = label_segments(_ranked_summary(6))

    assert [result[i] for i in range(6)] == [
        "Champions",
        "Loyal Customers",
        "Potential Loyalists",
        "At Risk",
        "Hibernating",
        "Lost",
    ]


def test_label_segments_supports_more_than_six_clusters():
    summary = pd.DataFrame(
        {
            "Avg_Recency": [1, 2, 3, 4, 5, 6, 7],
            "Avg_Frequency": [70, 60, 50, 40, 30, 20, 10],
            "Avg_Monetary": [700, 600, 500, 400, 300, 200, 100],
            "Avg_Return_Rate": [0, 0, 0, 0, 0, 0, 0],
        },
        index=pd.Index(range(7), name="Cluster"),
    )

    result = label_segments(summary)

    assert len(result) == 7
    assert result[0] == "Champions"
    assert result[6] == "Segment 6"


def test_label_segments_handles_zero_return_rate_variation():
    summary = make_cluster_summary()
    summary["Avg_Return_Rate"] = 0

    result = label_segments(summary)

    assert all("(High Returns)" not in name for name in result.values())


def test_label_segments_returns_integer_cluster_keys():
    summary = make_cluster_summary()

    result = label_segments(summary)

    assert all(isinstance(cluster_id, int) for cluster_id in result)


def test_run_pca_returns_two_dimensional_coordinates():
    from clustering import run_pca

    data = make_rfm_data(n=20)
    scaled_df = (data - data.mean()) / data.std()

    coords, pca = run_pca(scaled_df)

    assert coords.shape == (20, 2)
    assert pca.n_components_ == 2
    assert np.isfinite(coords).all()


def test_cluster_summary_returns_expected_metrics():
    from clustering import cluster_summary

    segmented = pd.DataFrame({
        "Customer ID": [1, 2, 3, 4],
        "Cluster": [0, 0, 1, 1],
        "Recency": [10, 20, 30, 40],
        "Frequency": [5, 10, 15, 20],
        "Monetary": [100, 200, 300, 400],
        "Return_Rate": [0.1, 0.2, 0.3, 0.4],
    })

    result = cluster_summary(segmented)

    assert len(result) == 2
    assert result.loc[0, "Customers"] == 2
    assert result.loc[1, "Customers"] == 2
    assert result.loc[0, "Avg_Recency"] == 15
    assert result.loc[1, "Avg_Monetary"] == 350
