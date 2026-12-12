"""Tests for Stage 2: file loading, validation, and profiling."""

from io import BytesIO
from pathlib import Path
import pandas as pd
import pytest

from src.ingestion.file_loader import (
    FileLoadError,
    load_file_from_bytes,
    load_local_file,
)
from src.ingestion.profiler import profile_dataset
from src.ingestion.validator import validate_dataframe


def test_valid_csv_upload_and_encoding_fallback():
    """Valid UTF-8 and cp1252 CSV files load cleanly into DataFrames."""
    csv_utf8 = "Name,Amount\nAlice,100\nBob,200\n".encode("utf-8")
    df_utf8, meta_utf8 = load_file_from_bytes("sales.csv", csv_utf8)
    assert len(df_utf8) == 2
    assert list(df_utf8.columns) == ["Name", "Amount"]
    assert meta_utf8["extension"] == "csv"

    # Non-UTF8 byte (cp1252 curly quote / accented char) should fall back gracefully
    csv_cp1252 = "City,Revenue\nCafé,150\nMünchen,250\n".encode("cp1252")
    df_cp1252, meta_cp1252 = load_file_from_bytes("cities.csv", csv_cp1252)
    assert len(df_cp1252) == 2
    assert "cp1252" in meta_cp1252["loader_detail"] or "latin-1" in meta_cp1252["loader_detail"]


def test_valid_excel_xlsx_upload():
    """Valid .xlsx files load cleanly using openpyxl."""
    sample_df = pd.DataFrame(
        {
            "Order ID": ["A1", "A2"],
            "Order Date": ["2025-01-01", "2025-01-02"],
            "Sales": [120.5, 340.0],
        }
    )
    buffer = BytesIO()
    sample_df.to_excel(buffer, index=False, engine="openpyxl")

    df_loaded, meta = load_file_from_bytes("orders.xlsx", buffer.getvalue())
    assert len(df_loaded) == 2
    assert list(df_loaded.columns) == ["Order ID", "Order Date", "Sales"]
    assert "openpyxl" in meta["loader_detail"]


def test_empty_file_and_headers_only_csv():
    """Zero-byte files raise FileLoadError and headers-only DataFrames fail validation."""
    with pytest.raises(FileLoadError, match="empty"):
        load_file_from_bytes("empty.csv", b"")

    with pytest.raises(FileLoadError, match="no columns or data"):
        load_file_from_bytes("whitespace.csv", b"   \n  ")

    headers_only = b"ColA,ColB\n"
    df_headers, _ = load_file_from_bytes("headers_only.csv", headers_only)
    validation = validate_dataframe(df_headers)
    assert validation["is_empty"] is True
    assert validation["is_valid"] is False


def test_invalid_files_and_size_limit():
    """Unsupported, corrupted, and oversized files raise clear FileLoadError messages."""
    with pytest.raises(FileLoadError, match="Unsupported file format"):
        load_file_from_bytes("notes.txt", b"hello world")

    with pytest.raises(FileLoadError, match="corrupted or invalid"):
        load_file_from_bytes("broken.xlsx", b"not-a-real-excel-zip")

    with pytest.raises(FileLoadError, match="upload limit"):
        load_file_from_bytes("huge.csv", b"a,b\n1,2\n" * 500, max_size_mb=0)

    with pytest.raises(FileLoadError, match="xlrd"):
        load_file_from_bytes("legacy.xls", b"dummy-xls-bytes")


def test_missing_values_and_duplicate_records():
    """Validator and profiler accurately report missing values and duplicates."""
    df = pd.DataFrame(
        {
            "Order ID": ["O1", "O1", "O2", None],
            "Region": ["East", "East", None, None],
            "Sales": [100.0, 100.0, 200.0, None],
        }
    )
    original_snapshot = df.copy(deep=True)

    validation = validate_dataframe(df)
    profile = profile_dataset(df, column_types=validation["column_types"])

    assert validation["is_valid"] is True
    assert validation["duplicate_rows_count"] == 1
    assert validation["empty_rows_count"] == 1
    assert validation["columns_with_missing"]["Region"] == 2
    assert profile["total_rows"] == 4
    assert profile["total_columns"] == 3
    assert profile["total_missing"] == 4
    assert profile["duplicate_rows"] == 1

    # Confirm original DataFrame was never mutated
    pd.testing.assert_frame_equal(df, original_snapshot)


def test_dataset_with_no_numeric_columns():
    """Datasets without numeric columns validate with a warning and profile cleanly."""
    df = pd.DataFrame(
        {
            "Customer": ["Acme", "Globex", "Initech"],
            "Signup Date": ["2025-02-01", "2025-02-15", "2025-03-01"],
            "Tier": ["Enterprise", "Starter", "Enterprise"],
        }
    )

    validation = validate_dataframe(df)
    profile = profile_dataset(df, column_types=validation["column_types"])

    assert validation["is_valid"] is True
    assert validation["column_types"]["numeric"] == []
    assert "Signup Date" in profile["possible_date_columns"]
    assert profile["numeric_summary"] == []
    assert any("No numeric columns" in w for w in validation["warnings"])
    assert len(profile["categorical_summary"]) == 2


def test_synthetic_sample_dataset():
    """The synthetic sample sales dataset loads, validates, and profiles cleanly."""
    sample_path = Path("data/sample_sales.csv")
    df, meta = load_local_file(sample_path)
    validation = validate_dataframe(df)
    profile = profile_dataset(df, column_types=validation["column_types"])

    expected_cols = [
        "Order ID",
        "Order Date",
        "Product",
        "Category",
        "Region",
        "Sales",
        "Quantity",
        "Profit",
        "Customer Segment",
    ]
    assert list(df.columns) == expected_cols
    assert 150 <= profile["total_rows"] <= 200
    assert profile["total_missing"] > 0
    assert profile["duplicate_rows"] > 0
    assert "Order Date" in profile["possible_date_columns"]
    assert set(["Sales", "Quantity", "Profit"]).issubset(
        set(profile["column_types"]["numeric"])
    )
    assert meta["extension"] == "csv"


def test_dataset_with_different_column_names():
    """Profiling works cleanly on datasets with completely different column names."""
    hr_csv = (
        "Employee ID,Hire Date,Department,Salary,Performance Score\n"
        "E-101,2022-03-14,Engineering,115000,4.6\n"
        "E-102,2023-07-01,Marketing,78000,4.2\n"
        "E-103,2021-11-20,Engineering,124000,4.8\n"
        "E-104,2024-01-10,Support,62000,3.9\n"
    ).encode("utf-8")

    df, _ = load_file_from_bytes("employees.csv", hr_csv)
    validation = validate_dataframe(df)
    profile = profile_dataset(df, column_types=validation["column_types"])

    assert validation["is_valid"] is True
    assert profile["total_rows"] == 4
    assert profile["total_columns"] == 5
    assert "Hire Date" in profile["possible_date_columns"]
    assert set(profile["column_types"]["numeric"]) == {"Salary", "Performance Score"}
    assert set(profile["column_types"]["categorical"]) == {"Employee ID", "Department"}
    salary_stats = [s for s in profile["numeric_summary"] if s["Column"] == "Salary"][0]
    assert salary_stats["Min"] == 62000.0
    assert salary_stats["Max"] == 124000.0

