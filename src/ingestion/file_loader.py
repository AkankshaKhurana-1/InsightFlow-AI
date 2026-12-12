"""Loads CSV and Excel files into Pandas DataFrames safely."""

from io import BytesIO
from importlib.util import find_spec
from pathlib import Path
from zipfile import BadZipFile
import pandas as pd

from config import MAX_FILE_SIZE_MB


class FileLoadError(Exception):
    """Raised when an uploaded or local dataset file cannot be loaded."""


def get_supported_extensions() -> list[str]:
    """Return file extensions supported by the currently installed libraries."""
    extensions = ["csv"]
    if find_spec("openpyxl") is not None:
        extensions.append("xlsx")
    if find_spec("xlrd") is not None:
        extensions.append("xls")
    return extensions


def format_file_size(size_bytes: int) -> str:
    """Convert a byte count into a human-readable file size string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _validate_file_metadata(
    filename: str,
    file_bytes: bytes,
    max_size_mb: int = MAX_FILE_SIZE_MB,
) -> str:
    """Validate filename, extension, non-empty content, and file size limit."""
    if not filename or "." not in filename:
        raise FileLoadError("Invalid file name. Please upload a .csv or Excel file.")

    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in {"csv", "xlsx", "xls"}:
        supported = ", ".join(f".{ext}" for ext in get_supported_extensions())
        raise FileLoadError(
            f"Unsupported file format '.{extension}'. Supported formats: {supported}."
        )

    if len(file_bytes) == 0:
        raise FileLoadError(f"The file '{filename}' is empty (0 bytes).")

    max_bytes = max_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        actual_size = format_file_size(len(file_bytes))
        raise FileLoadError(
            f"The file '{filename}' ({actual_size}) exceeds the {max_size_mb} MB upload limit."
        )

    return extension


def _load_csv_bytes(file_bytes: bytes) -> tuple[pd.DataFrame, str]:
    """Read CSV bytes into a DataFrame while trying common text encodings."""
    encodings_to_try = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]
    last_decode_error = None

    for encoding in encodings_to_try:
        try:
            text_buffer = BytesIO(file_bytes)
            df = pd.read_csv(text_buffer, encoding=encoding)
            return df, encoding
        except UnicodeDecodeError as exc:
            last_decode_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise FileLoadError("The CSV file has no columns or data to read.") from exc
        except pd.errors.ParserError as exc:
            raise FileLoadError(
                "Could not parse the CSV file. Please check that it is a valid comma-separated file."
            ) from exc
        except Exception as exc:
            raise FileLoadError(f"Unexpected error while reading CSV file: {exc}") from exc

    raise FileLoadError(
        f"Could not decode the CSV file using standard encodings ({last_decode_error})."
    )


def _load_excel_bytes(file_bytes: bytes, extension: str) -> tuple[pd.DataFrame, str]:
    """Read Excel (.xlsx or .xls) bytes into a DataFrame using installed engines."""
    if extension == "xlsx":
        if find_spec("openpyxl") is None:
            raise FileLoadError("Excel (.xlsx) support requires the 'openpyxl' library.")
        engine = "openpyxl"
    elif extension == "xls":
        if find_spec("xlrd") is None:
            raise FileLoadError(
                "Legacy .xls files require the 'xlrd' library, which is not installed. "
                "Please save the file as .xlsx or .csv and upload again."
            )
        engine = "xlrd"
    else:
        raise FileLoadError(f"Unsupported Excel format '.{extension}'.")

    try:
        df = pd.read_excel(BytesIO(file_bytes), engine=engine)
        return df, engine
    except (BadZipFile, ValueError, OSError) as exc:
        raise FileLoadError(
            f"The Excel file appears corrupted or invalid: {exc}"
        ) from exc
    except Exception as exc:
        raise FileLoadError(f"Unexpected error while reading Excel file: {exc}") from exc


def load_file_from_bytes(
    filename: str,
    file_bytes: bytes,
    max_size_mb: int = MAX_FILE_SIZE_MB,
) -> tuple[pd.DataFrame, dict]:
    """Load a CSV or Excel file from raw bytes and return (DataFrame, metadata)."""
    extension = _validate_file_metadata(filename, file_bytes, max_size_mb=max_size_mb)

    if extension == "csv":
        df, detail = _load_csv_bytes(file_bytes)
        source_info = f"Text encoding: {detail}"
    else:
        df, detail = _load_excel_bytes(file_bytes, extension)
        source_info = f"Excel engine: {detail}"

    if len(df.columns) == 0:
        raise FileLoadError(f"The file '{filename}' contains no columns.")

    metadata = {
        "filename": filename,
        "extension": extension,
        "size_bytes": len(file_bytes),
        "size_formatted": format_file_size(len(file_bytes)),
        "loader_detail": source_info,
    }
    return df, metadata


def load_uploaded_file(
    uploaded_file,
    max_size_mb: int = MAX_FILE_SIZE_MB,
) -> tuple[pd.DataFrame, dict]:
    """Load a Streamlit UploadedFile object safely into a DataFrame."""
    if uploaded_file is None:
        raise FileLoadError("No file was provided.")

    filename = getattr(uploaded_file, "name", "")
    if hasattr(uploaded_file, "getvalue"):
        file_bytes = uploaded_file.getvalue()
    else:
        file_bytes = uploaded_file.read()

    return load_file_from_bytes(filename, file_bytes, max_size_mb=max_size_mb)


def load_local_file(
    file_path: str | Path,
    max_size_mb: int = MAX_FILE_SIZE_MB,
) -> tuple[pd.DataFrame, dict]:
    """Load a local CSV or Excel file from disk safely into a DataFrame."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileLoadError(f"File not found: {path}")

    file_bytes = path.read_bytes()
    return load_file_from_bytes(path.name, file_bytes, max_size_mb=max_size_mb)
