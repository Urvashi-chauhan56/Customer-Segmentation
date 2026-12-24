import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.clustering import evaluate_k_range, project_pca_2d, run_kmeans
from src.config import (
    DEFAULT_FEATURES,
    DEFAULT_ID_COLUMNS,
    DEFAULT_K,
    DEFAULT_N_INIT,
    DEFAULT_RANDOM_STATE,
    SAMPLE_CUSTOMERS_PATH,
)
from src.data_loader import generate_sample_customers, load_csv
from src.exceptions import SegmentationError
from src.exporter import export_assignments_csv
from src.preprocessing import prepare_features
from src.profiling import build_cluster_profiles
from src.validation import validate_dataset

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🧩",
    layout="wide",
)

# Dark navy glassmorphic theme
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 80% 15%, rgba(34, 211, 238, 0.14), transparent 35%),
                    linear-gradient(135deg, #0B1220 0%, #111D30 50%, #0D1829 100%);
        color: #F1F5F9;
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #090F1D 0%, #101B2E 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.15);
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    .hero-card {
        background: rgba(23, 35, 56, 0.72);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #06B6D4 0%, #2DD4BF 100%) !important;
        color: #0B1220 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
    }
    div[data-testid="stMetric"] {
        background: rgba(23, 35, 56, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    div[data-testid="stMetricLabel"] { color: #94A3B8 !important; }
    div[data-testid="stMetricValue"] { color: #F8FAFC !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    st.sidebar.title("🧩 Segmentation")
    st.sidebar.caption("K-Means • Reproducible • Interpretable")

    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Upload & Explore", "Clustering & Evaluation", "Segment Profiles & Export"],
    )

    df = st.session_state.get("cust_df")
    result = st.session_state.get("cluster_result")

    # --- Overview ---
    if page == "Overview":
        st.markdown(
            """
            <div class="hero-card">
                <div style="color:#38BDF8;font-size:0.8rem;font-weight:700;letter-spacing:0.06em;">
                    UNSUPERVISED LEARNING WORKFLOW
                </div>
                <h1 style="margin:0.4rem 0;color:#F8FAFC;">
                    Discover meaningful patterns in customer behaviour.
                </h1>
                <p style="color:#CBD5E1;margin-bottom:0;">
                    Upload a customer dataset, exclude identifier columns, evaluate K values with
                    Inertia & Silhouette Score, and inspect neutral cluster profiles in original units.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if df is None:
            st.info("Go to **Upload & Explore** to upload a CSV or load the synthetic sample dataset.")
            if st.button("Quick Start: Load Sample Customers"):
                path = generate_sample_customers(SAMPLE_CUSTOMERS_PATH, n_rows=240, seed=42)
                st.session_state["cust_df"] = load_csv(path)
                st.rerun()
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Customers Loaded", f"{len(df):,}")
            c2.metric("Columns", len(df.columns))
            c3.metric("Selected K", result["k"] if result else "—")
            c4.metric(
                "Silhouette Score",
                result["silhouette"] if result and result["silhouette"] is not None else "—",
            )

        st.caption(
            "Note: Cluster IDs are arbitrary identifiers, not ordinal rankings or fixed personas. "
            "Always interpret segments alongside domain context."
        )

    # --- Upload & Explore ---
    elif page == "Upload & Explore":
        st.title("Upload & Validate Customer Data")
        col1, col2 = st.columns([2, 1])
        with col1:
            uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])
        with col2:
            if st.button("Generate & Load Sample Data", use_container_width=True):
                path = generate_sample_customers(SAMPLE_CUSTOMERS_PATH, n_rows=240, seed=42)
                st.session_state["cust_df"] = load_csv(path)
                st.session_state.pop("cluster_result", None)
                st.success(f"Loaded synthetic sample dataset (`{path.name}`, 240 rows).")
                st.rerun()

        if uploaded is not None:
            try:
                st.session_state["cust_df"] = load_csv(uploaded)
                st.session_state.pop("cluster_result", None)
                st.success("CSV uploaded successfully.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}")

        if df is not None:
            report = validate_dataset(df)
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows", report.row_count)
            c2.metric("Numeric Features", len(report.numeric_columns))
            c3.metric("Duplicate Rows", report.duplicate_rows)

            for w in report.warnings:
                st.warning(w)

            st.subheader("Data Preview (First 10 Rows)")
            st.dataframe(df.head(10), use_container_width=True)

            st.subheader("Summary Statistics")
            st.dataframe(df.describe().round(2), use_container_width=True)

    # --- Clustering & Evaluation ---
    elif page == "Clustering & Evaluation":
        st.title("Feature Setup & K-Means Clustering")
        if df is None:
            st.info("Load a dataset on **Upload & Explore** first.")
            return

        report = validate_dataset(df)
        id_candidates = [c for c in df.columns if c.lower() in DEFAULT_ID_COLUMNS]
        id_col = st.selectbox(
            "Identifier Column (excluded from clustering features)",
            options=["(None)"] + list(df.columns),
            index=(1 + list(df.columns).index(id_candidates[0])) if id_candidates else 0,
        )
        selected_id_col = None if id_col == "(None)" else id_col

        available_features = [c for c in report.numeric_columns if c != selected_id_col]
        default_feats = [c for c in DEFAULT_FEATURES if c in available_features] or available_features[:3]

        with st.form("cluster_form"):
            feature_cols = st.multiselect("Select Numeric Features", options=available_features, default=default_feats)
            c1, c2, c3 = st.columns(3)
            missing_policy = c1.selectbox("Missing Value Policy", ["median", "mean", "drop_rows"])
            scale_features = c2.checkbox("Standardise Features (StandardScaler)", value=True)
            k_val = c3.number_input("Number of Clusters (K)", min_value=2, max_value=12, value=DEFAULT_K, step=1)

            c4, c5 = st.columns(2)
            random_state = c4.number_input("Random Seed", min_value=0, value=DEFAULT_RANDOM_STATE, step=1)
            n_init = c5.number_input("n_init", min_value=1, max_value=50, value=DEFAULT_N_INIT, step=1)

            run_clicked = st.form_submit_button("Run K-Means & Evaluate K Range")

        if run_clicked:
            try:
                X_ready, work_df, prep_meta = prepare_features(
                    df,
                    feature_cols=feature_cols,
                    missing_policy=missing_policy,
                    scale_features=scale_features,
                )
                res = run_kmeans(X_ready, k=int(k_val), random_state=int(random_state), n_init=int(n_init))
                k_eval = evaluate_k_range(
                    X_ready, k_min=2, k_max=8, random_state=int(random_state), n_init=int(n_init)
                )
                coords, var_pct = project_pca_2d(X_ready)

                aligned_df = df.loc[work_df.index].copy()
                profiles = build_cluster_profiles(aligned_df, res["labels"], feature_cols)

                st.session_state["cluster_result"] = {
                    **res,
                    "k_eval": k_eval,
                    "pca_coords": coords,
                    "pca_var_pct": var_pct,
                    "profiles": profiles,
                    "aligned_df": aligned_df,
                    "id_col": selected_id_col,
                    "prep_meta": prep_meta,
                }
                result = st.session_state["cluster_result"]
                st.success(f"Clustering complete! K={res['k']}, Inertia={res['inertia']}, Silhouette={res['silhouette']}")
            except SegmentationError as exc:
                st.error(str(exc))

        if result:
            k_eval_df = pd.DataFrame(result["k_eval"])
            if not k_eval_df.empty:
                c1, c2 = st.columns(2)
                with c1:
                    st.subheader("Elbow Method (Inertia)")
                    fig, ax = plt.subplots(figsize=(6, 3.6))
                    sns.lineplot(data=k_eval_df, x="k", y="inertia", marker="o", color="#2DD4BF", ax=ax)
                    ax.set_xlabel("Number of Clusters (K)")
                    ax.set_ylabel("Inertia")
                    st.pyplot(fig)
                with c2:
                    st.subheader("Silhouette Score by K")
                    fig2, ax2 = plt.subplots(figsize=(6, 3.6))
                    sns.lineplot(data=k_eval_df, x="k", y="silhouette", marker="o", color="#38BDF8", ax=ax2)
                    ax2.set_xlabel("Number of Clusters (K)")
                    ax2.set_ylabel("Silhouette Score")
                    st.pyplot(fig2)

            if result["pca_coords"] is not None:
                st.subheader("2D PCA Projection (Visualisation Only)")
                coords = result["pca_coords"]
                var_pct = result["pca_var_pct"]
                plot_df = pd.DataFrame(
                    {
                        "PC1": coords[:, 0],
                        "PC2": coords[:, 1],
                        "Cluster": [f"Cluster {int(l)}" for l in result["labels"]],
                    }
                )
                fig3, ax3 = plt.subplots(figsize=(9, 4.2))
                sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="Cluster", palette="tab10", alpha=0.8, ax=ax3)
                ax3.set_xlabel(f"PC1 ({var_pct[0]}% variance)")
                ax3.set_ylabel(f"PC2 ({var_pct[1]}% variance)")
                ax3.set_title("Customer Clusters Projected onto 2 Principal Components")
                st.pyplot(fig3)

    # --- Segment Profiles & Export ---
    elif page == "Segment Profiles & Export":
        st.title("Segment Profiles & Safe Export")
        if not result:
            st.info("Run clustering on **Clustering & Evaluation** first.")
            return

        profiles = result["profiles"]
        st.subheader("Cluster Profiles (Original Feature Units)")
        st.dataframe(profiles, use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 3.6))
        sns.barplot(data=profiles, x="cluster_id", y="count", color="#2DD4BF", ax=ax)
        ax.set_xlabel("Cluster ID (arbitrary identifier)")
        ax.set_ylabel("Customer Count")
        st.pyplot(fig)

        st.subheader("Export Minimal Assignments")
        csv_bytes = export_assignments_csv(
            result["aligned_df"],
            result["labels"],
            id_col=result["id_col"],
        )
        st.download_button(
            "Download Cluster Assignments (CSV)",
            data=csv_bytes,
            file_name="customer_cluster_assignments.csv",
            mime="text/csv",
        )
        st.caption(
            f"Run settings: K={result['k']}, random_state={result['random_state']}, "
            f"n_init={result['n_init']}, scaled={result['prep_meta']['scaled']}."
        )


if __name__ == "__main__":
    main()