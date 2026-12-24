# Customer Segmentation (K-Means Clustering) 🧩📊

A reproducible **Customer Segmentation** workflow and interactive dashboard built with **Python, Pandas, NumPy, Scikit-learn, Matplotlib/Seaborn, and Streamlit**. It applies K-Means clustering to approved customer behaviour features, evaluates cluster counts with Inertia and Silhouette Score, and generates interpretable segment profiles in original feature units.

## Features
- **Strict Identifier Exclusion:** Keeps `customer_id` (and other record keys) separate from model features so IDs never leak into distance-based clustering.
- **Reproducible Preprocessing:** Supports configurable missing-value policies (`median`, `mean`, `drop_rows`), `StandardScaler` scaling, explicit `random_state`, and `n_init`.
- **Multi-K Evaluation & Visualisation:** Plots **Elbow (Inertia)** and **Silhouette Score** across a range of `K` values, plus a 2D **PCA Projection** scatter plot (components clearly labelled as variance explained).
- **Neutral Segment Profiles:** Summarises cluster counts, share percentages, and feature means in original units using arbitrary neutral IDs (`Cluster 0`, `Cluster 1`, etc.) rather than unsupported persona labels.
- **Safe Minimal CSV Export:** Exports only record keys and assigned cluster IDs with CSV formula-injection neutralisation.

## Limitations
Cluster IDs are arbitrary identifiers, not ordinal rankings or fixed customer personas. K-Means favours roughly spherical clusters and is sensitive to scaling, outliers, and the choice of `K`. Always interpret segments alongside domain context.

## Tech Stack
- **Python 3.10+**
- **Pandas & NumPy** (Data loading, validation & profiling)
- **Scikit-learn** (`StandardScaler`, `SimpleImputer`, `KMeans`, `PCA`, `silhouette_score`)
- **Matplotlib & Seaborn** (Elbow, Silhouette, PCA scatter & distribution plots)
- **Streamlit** (Dark navy glassmorphic UI)
- **Pytest** (Reproducibility, validation, invalid-K & CSV-safety tests)

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run automated tests
```bash
python -m pytest
```

### 3. Launch the app
```bash
streamlit run app.py
```

## Project Structure
- `app.py` — Streamlit web interface
- `src/` — Modular backend (`config.py`, `exceptions.py`, `data_loader.py`, `validation.py`, `preprocessing.py`, `clustering.py`, `profiling.py`, `exporter.py`)
- `tests/test_segmentation.py` — Pytest test suite
