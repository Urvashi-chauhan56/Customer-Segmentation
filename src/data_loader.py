from pathlib import Path
import numpy as np
import pandas as pd

from src.config import SAMPLE_CUSTOMERS_PATH


def generate_sample_customers(
    output_path: Path | str = SAMPLE_CUSTOMERS_PATH, n_rows: int = 240, seed: int = 42
) -> Path:
    """Generate a synthetic customer behaviour CSV with separated segments for demos."""
    rng = np.random.default_rng(seed)
    per_group = n_rows // 4

    segments = [
        # (recency_days, purchase_frequency, average_order_value, annual_income)
        (15, 22, 3200, 950000),   # Frequent / high-value
        (25, 14, 1500, 520000),   # Regular / moderate
        (110, 4, 2800, 880000),   # Infrequent / high-ticket
        (140, 3, 700, 340000),    # Low-recency / low-spend
    ]

    rows = []
    cid = 1
    for rec, freq, aov, inc in segments:
        r_vals = np.clip(rng.normal(rec, 12, per_group), 1, 365).round(0)
        f_vals = np.clip(rng.normal(freq, 3, per_group), 1, 60).round(0)
        a_vals = np.clip(rng.normal(aov, 350, per_group), 100, 15000).round(2)
        i_vals = np.clip(rng.normal(inc, 85000, per_group), 150000, 2500000).round(0)

        for r, f, a, i in zip(r_vals, f_vals, a_vals, i_vals):
            rows.append(
                {
                    "customer_id": f"CUST-{cid:04d}",
                    "recency_days": int(r),
                    "purchase_frequency": int(f),
                    "average_order_value": float(a),
                    "annual_income": float(i),
                }
            )
            cid += 1

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_csv(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df.columns = [str(c).strip() for c in df.columns]
    return df