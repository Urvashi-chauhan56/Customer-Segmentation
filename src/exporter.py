import csv
import io
import pandas as pd


def neutralize_csv_cell(value) -> str:
    text = str(value if value is not None else "")
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{text}"
    return text


def export_assignments_csv(df: pd.DataFrame, labels, id_col: str | None = None) -> bytes:
    """Export minimal cluster assignments with CSV formula-injection protection."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    header = [id_col if id_col else "record_index", "cluster_id"]
    writer.writerow(header)

    for idx, lbl in enumerate(labels):
        rec_key = df.iloc[idx][id_col] if id_col and id_col in df.columns else idx
        writer.writerow([neutralize_csv_cell(rec_key), f"Cluster {int(lbl)}"])
    return buf.getvalue().encode("utf-8")