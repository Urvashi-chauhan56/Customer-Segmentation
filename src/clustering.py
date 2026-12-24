import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.exceptions import InsufficientSamplesError, InvalidKError


def _safe_silhouette(X: np.ndarray, labels: np.ndarray) -> float | None:
    unique_labels = len(set(labels))
    if unique_labels < 2 or unique_labels >= len(X):
        return None
    try:
        return round(float(silhouette_score(X, labels)), 4)
    except Exception:
        return None


def run_kmeans(
    X: np.ndarray, k: int, random_state: int = 42, n_init: int = 10
) -> dict:
    n_samples = len(X)
    if n_samples < 3:
        raise InsufficientSamplesError("Provide at least 3 usable records for K-Means clustering.")
    if not isinstance(k, int) or k < 2 or k >= n_samples:
        raise InvalidKError(f"K must be an integer between 2 and {n_samples - 1}.")

    model = KMeans(n_clusters=k, random_state=int(random_state), n_init=int(n_init))
    labels = model.fit_predict(X)
    inertia = round(float(model.inertia_), 2)
    sil = _safe_silhouette(X, labels)

    return {
        "model": model,
        "labels": labels,
        "k": k,
        "inertia": inertia,
        "silhouette": sil,
        "random_state": int(random_state),
        "n_init": int(n_init),
    }


def evaluate_k_range(
    X: np.ndarray, k_min: int = 2, k_max: int = 8, random_state: int = 42, n_init: int = 10
) -> list[dict]:
    max_valid = min(k_max, len(X) - 1)
    if max_valid < 2:
        return []
    results = []
    for k in range(max(2, k_min), max_valid + 1):
        res = run_kmeans(X, k=k, random_state=random_state, n_init=n_init)
        results.append({"k": k, "inertia": res["inertia"], "silhouette": res["silhouette"]})
    return results


def project_pca_2d(X: np.ndarray) -> tuple[np.ndarray | None, list[float]]:
    """Project scaled features into 2D PCA components for visualization only."""
    if X.shape[1] < 2:
        return None, []
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    var_pct = [round(float(v) * 100, 1) for v in pca.explained_variance_ratio_]
    return coords, var_pct