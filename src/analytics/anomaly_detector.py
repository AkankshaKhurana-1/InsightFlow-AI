"""Detects statistical outliers using IQR and Z-score methods without mutating data."""

import pandas as pd

from src.ingestion.validator import detect_column_types


ANOMALY_DISCLAIMER = (
    "An anomaly is a statistically unusual observation. "
    "It is not automatically an error, fraud or suspicious activity."
)
ANOMALY_METHODS = ["IQR", "Z-score"]


def detect_anomalies(
    df: pd.DataFrame,
    column: str,
    method: str = "IQR",
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
) -> dict:
    """Detect statistical anomalies in a single numeric column using IQR or Z-score."""
    if df is None or df.empty or len(df.columns) == 0:
        return {
            "status": "error",
            "message": "The dataset is empty. Load a dataset with rows before running anomaly detection.",
            "column": column,
            "method": method,
            "threshold_label": "",
            "total_analyzed": 0,
            "missing_excluded": 0,
            "anomaly_count": 0,
            "anomaly_percentage": 0.0,
            "bounds": {},
            "flagged_df": pd.DataFrame(),
            "annotated_df": pd.DataFrame(),
            "warnings": [],
        }

    if not column or column not in df.columns:
        return {
            "status": "error",
            "message": f"Column '{column}' was not found in the dataset.",
            "column": column,
            "method": method,
            "threshold_label": "",
            "total_analyzed": 0,
            "missing_excluded": 0,
            "anomaly_count": 0,
            "anomaly_percentage": 0.0,
            "bounds": {},
            "flagged_df": pd.DataFrame(),
            "annotated_df": pd.DataFrame(),
            "warnings": [],
        }

    col_types = detect_column_types(df)
    if column not in col_types["numeric"]:
        return {
            "status": "error",
            "message": f"Column '{column}' is not numeric. Anomaly detection requires a numeric column.",
            "column": column,
            "method": method,
            "threshold_label": "",
            "total_analyzed": 0,
            "missing_excluded": 0,
            "anomaly_count": 0,
            "anomaly_percentage": 0.0,
            "bounds": {},
            "flagged_df": pd.DataFrame(),
            "annotated_df": pd.DataFrame(),
            "warnings": [],
        }

    if method not in ANOMALY_METHODS:
        return {
            "status": "error",
            "message": f"Unsupported detection method '{method}'. Choose IQR or Z-score.",
            "column": column,
            "method": method,
            "threshold_label": "",
            "total_analyzed": 0,
            "missing_excluded": 0,
            "anomaly_count": 0,
            "anomaly_percentage": 0.0,
            "bounds": {},
            "flagged_df": pd.DataFrame(),
            "annotated_df": pd.DataFrame(),
            "warnings": [],
        }

    numeric_series = pd.to_numeric(df[column], errors="coerce")
    valid_mask = numeric_series.notna()
    valid_values = numeric_series[valid_mask]
    total_analyzed = int(len(valid_values))
    missing_excluded = int(len(df) - total_analyzed)

    warnings_list: list[str] = []
    if missing_excluded > 0:
        warnings_list.append(f"Excluded {missing_excluded:,} row(s) with missing values in '{column}'.")

    if total_analyzed == 0:
        return {
            "status": "warning",
            "message": f"Column '{column}' contains only missing values.",
            "column": column,
            "method": method,
            "threshold_label": "",
            "total_analyzed": 0,
            "missing_excluded": missing_excluded,
            "anomaly_count": 0,
            "anomaly_percentage": 0.0,
            "bounds": {},
            "flagged_df": pd.DataFrame(),
            "annotated_df": pd.DataFrame(),
            "warnings": warnings_list,
        }

    # Handle constant column cleanly
    if valid_values.nunique() == 1:
        const_val = float(valid_values.iloc[0])
        annotated = pd.DataFrame(
            {
                "Row Index": valid_values.index,
                column: valid_values.values,
                "Status": "Normal",
            }
        )
        warnings_list.append(
            f"All {total_analyzed:,} valid values in '{column}' equal {const_val:,.2f} (constant column); 0 anomalies detected."
        )
        return {
            "status": "warning",
            "message": f"Constant column '{column}': no statistical outliers can exist when every value is identical.",
            "column": column,
            "method": method,
            "threshold_label": f"{iqr_multiplier} × IQR" if method == "IQR" else f"|Z| > {z_threshold}",
            "total_analyzed": total_analyzed,
            "missing_excluded": missing_excluded,
            "anomaly_count": 0,
            "anomaly_percentage": 0.0,
            "bounds": {"q1": const_val, "q3": const_val, "iqr": 0.0, "lower": const_val, "upper": const_val, "mean": const_val, "std": 0.0},
            "flagged_df": pd.DataFrame(),
            "annotated_df": annotated,
            "warnings": warnings_list,
        }

    if total_analyzed < 4:
        warnings_list.append(
            f"Small sample size ({total_analyzed} records): statistical outlier thresholds may be less reliable."
        )

    if method == "IQR":
        if iqr_multiplier <= 0:
            return {
                "status": "error",
                "message": "IQR multiplier must be greater than 0.",
                "column": column,
                "method": method,
                "threshold_label": "",
                "total_analyzed": total_analyzed,
                "missing_excluded": missing_excluded,
                "anomaly_count": 0,
                "anomaly_percentage": 0.0,
                "bounds": {},
                "flagged_df": pd.DataFrame(),
                "annotated_df": pd.DataFrame(),
                "warnings": warnings_list,
            }

        q1 = float(valid_values.quantile(0.25))
        q3 = float(valid_values.quantile(0.75))
        iqr = float(q3 - q1)
        lower_bound = float(q1 - iqr_multiplier * iqr)
        upper_bound = float(q3 + iqr_multiplier * iqr)

        is_low = valid_values < lower_bound
        is_high = valid_values > upper_bound
        is_anomaly = is_low | is_high

        flagged_df = df.loc[valid_values.index[is_anomaly]].copy()
        reasons = []
        for idx, val in valid_values[is_anomaly].items():
            if val < lower_bound:
                reasons.append(f"Value ({val:,.2f}) is below Lower Bound ({lower_bound:,.2f})")
            else:
                reasons.append(f"Value ({val:,.2f}) exceeds Upper Bound ({upper_bound:,.2f})")
        flagged_df["Anomaly Reason"] = reasons

        annotated_df = pd.DataFrame(
            {
                "Row Index": valid_values.index,
                column: valid_values.values,
                "Status": ["Anomaly" if flag else "Normal" for flag in is_anomaly],
            }
        )

        bounds = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower": round(lower_bound, 4),
            "upper": round(upper_bound, 4),
        }
        threshold_label = f"{iqr_multiplier} × IQR"

    else:
        # Z-score method
        if z_threshold <= 0:
            return {
                "status": "error",
                "message": "Z-score threshold must be greater than 0.",
                "column": column,
                "method": method,
                "threshold_label": "",
                "total_analyzed": total_analyzed,
                "missing_excluded": missing_excluded,
                "anomaly_count": 0,
                "anomaly_percentage": 0.0,
                "bounds": {},
                "flagged_df": pd.DataFrame(),
                "annotated_df": pd.DataFrame(),
                "warnings": warnings_list,
            }

        mean_val = float(valid_values.mean())
        std_val = float(valid_values.std(ddof=1))
        if pd.isna(std_val) or std_val == 0:
            annotated = pd.DataFrame(
                {
                    "Row Index": valid_values.index,
                    column: valid_values.values,
                    "Status": "Normal",
                }
            )
            warnings_list.append("Standard deviation is 0; Z-scores cannot be computed.")
            return {
                "status": "warning",
                "message": "Standard deviation is 0; no Z-score anomalies detected.",
                "column": column,
                "method": method,
                "threshold_label": f"|Z| > {z_threshold}",
                "total_analyzed": total_analyzed,
                "missing_excluded": missing_excluded,
                "anomaly_count": 0,
                "anomaly_percentage": 0.0,
                "bounds": {"mean": round(mean_val, 4), "std": 0.0, "z_threshold": z_threshold},
                "flagged_df": pd.DataFrame(),
                "annotated_df": annotated,
                "warnings": warnings_list,
            }

        z_scores = (valid_values - mean_val) / std_val
        is_anomaly = z_scores.abs() > z_threshold

        flagged_df = df.loc[valid_values.index[is_anomaly]].copy()
        flagged_z = z_scores[is_anomaly]
        flagged_df["Z-Score"] = [round(float(z), 3) for z in flagged_z]
        flagged_df["Anomaly Reason"] = [
            f"Z-score = {z:+.2f} (|Z| > {z_threshold})" for z in flagged_z
        ]

        annotated_df = pd.DataFrame(
            {
                "Row Index": valid_values.index,
                column: valid_values.values,
                "Status": ["Anomaly" if flag else "Normal" for flag in is_anomaly],
            }
        )

        bounds = {
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
            "z_threshold": float(z_threshold),
            "lower": round(mean_val - z_threshold * std_val, 4),
            "upper": round(mean_val + z_threshold * std_val, 4),
        }
        threshold_label = f"|Z| > {z_threshold}"

    anomaly_count = int(len(flagged_df))
    anomaly_pct = round((anomaly_count / total_analyzed) * 100, 2) if total_analyzed > 0 else 0.0

    return {
        "status": "success",
        "message": (
            f"Analyzed {total_analyzed:,} record(s) in '{column}' using {method} ({threshold_label}): "
            f"flagged {anomaly_count:,} anomalous record(s) ({anomaly_pct}%)."
        ),
        "column": column,
        "method": method,
        "threshold_label": threshold_label,
        "total_analyzed": total_analyzed,
        "missing_excluded": missing_excluded,
        "anomaly_count": anomaly_count,
        "anomaly_percentage": anomaly_pct,
        "bounds": bounds,
        "flagged_df": flagged_df.reset_index(drop=True),
        "annotated_df": annotated_df,
        "warnings": warnings_list,
    }


def summarize_anomalies_across_columns(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    method: str = "IQR",
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
) -> list[dict]:
    """Run anomaly detection summary across numeric columns without modifying df."""
    if df is None or df.empty:
        return []

    if numeric_cols is None:
        numeric_cols = detect_column_types(df)["numeric"]

    summaries: list[dict] = []
    for col in numeric_cols:
        res = detect_anomalies(
            df,
            column=col,
            method=method,
            iqr_multiplier=iqr_multiplier,
            z_threshold=z_threshold,
        )
        if res["status"] in {"success", "warning"}:
            summaries.append(
                {
                    "Column": col,
                    "Method": res["method"],
                    "Records Analyzed": res["total_analyzed"],
                    "Anomalies": res["anomaly_count"],
                    "Anomaly %": res["anomaly_percentage"],
                    "Lower Bound": res["bounds"].get("lower"),
                    "Upper Bound": res["bounds"].get("upper"),
                }
            )
    return summaries
