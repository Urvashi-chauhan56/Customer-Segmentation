import pandas as pd


def build_cluster_profiles(
    original_df: pd.DataFrame, labels, feature_cols: list[str]
) -> pd.DataFrame:
    """Summarise each neutral cluster ID in original feature units."""
    df_prof = original_df.copy()
    df_prof["cluster_id"] = [f"Cluster {int(lbl)}" for lbl in labels]

    size_series = df_prof.groupby("cluster_id").size().rename("count")
    means = df_prof.groupby("cluster_id")[feature_cols].mean().round(2)
    profile = pd.concat([size_series, means], axis=1).reset_index()
    profile["share_pct"] = (profile["count"] / len(df_prof) * 100).round(1)
    return profile.sort_values("cluster_id").reset_index(drop=True)