from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"

SAMPLE_CUSTOMERS_PATH = DATA_DIR / "sample_customers.csv"

DEFAULT_ID_COLUMNS = ["customer_id", "id", "record_id", "user_id"]
DEFAULT_FEATURES = [
    "recency_days",
    "purchase_frequency",
    "average_order_value",
    "annual_income",
]

DEFAULT_K = 4
DEFAULT_RANDOM_STATE = 42
DEFAULT_N_INIT = 10