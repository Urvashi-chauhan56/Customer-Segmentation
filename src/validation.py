from dataclasses import dataclass, field
import pandas as pd


@dataclass
class ValidationReport:
    valid: bool
    row_count: int
    column_count: int
    duplicate_rows: int
    numeric_columns: list[str] = field(default_factory=list)
    all_null_columns: list[str] = field(default_factory=list)
    missing_summary: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def validate_dataset(df: pd.DataFrame) -> ValidationReport:
    if df.empty:
        return ValidationReport(
            valid=False, row_count=0, column_count=len(df.columns), duplicate_rows=0,
            warnings=["Uploaded CSV is empty."]
        )

    warnings: list[str] = []
    all_null_cols = [c for c in df.columns if df[c].isna().all()]
    if all_null_cols:
        warnings.append(f"All-null column(s) detected and cannot be used: {', '.join(all_null_cols)}.")

    dup_rows = int(df.duplicated().sum())
    if dup_rows > 0:
        warnings.append(f"Detected {dup_rows} exact duplicate row(s).")

    numeric_cols = [
        c for c in df.columns
        if c not in all_null_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    missing_summary = {c: int(df[c].isna().sum()) for c in df.columns}

    return ValidationReport(
        valid=len(numeric_cols) >= 1,
        row_count=len(df),
        column_count=len(df.columns),
        duplicate_rows=dup_rows,
        numeric_columns=numeric_cols,
        all_null_columns=all_null_cols,
        missing_summary=missing_summary,
        warnings=warnings,
    )