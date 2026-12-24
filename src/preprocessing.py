import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.exceptions import InvalidFeatureError


def prepare_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    missing_policy: str = "median",
    scale_features: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Validate, impute, and scale approved numeric features while keeping IDs separate."""
    if not feature_cols:
        raise InvalidFeatureError("Select at least one numeric feature for clustering.")

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise InvalidFeatureError(f"Selected feature(s) missing from dataset: {', '.join(missing)}.")

    work = df[feature_cols].copy()
    for col in feature_cols:
        if work[col].isna().all():
            raise InvalidFeatureError(f"Feature '{col}' is entirely null and cannot be clustered.")
        if not pd.api.types.is_numeric_dtype(work[col]):
            raise InvalidFeatureError(f"Feature '{col}' must be numeric.")

    if missing_policy == "drop_rows":
        work = work.dropna(axis=0)
        X_num = work.to_numpy(dtype=float)
    else:
        strategy = "mean" if missing_policy == "mean" else "median"
        imputer = SimpleImputer(strategy=strategy)
        X_num = imputer.fit_transform(work)

    if scale_features:
        scaler = StandardScaler()
        X_ready = scaler.fit_transform(X_num)
    else:
        X_ready = X_num

    meta = {
        "feature_cols": list(feature_cols),
        "missing_policy": missing_policy,
        "scaled": bool(scale_features),
        "rows_used": int(len(work)),
    }
    return X_ready, work, meta