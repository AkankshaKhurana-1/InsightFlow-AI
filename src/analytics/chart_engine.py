"""Builds interactive Plotly Express charts with automatic column selection."""

import warnings
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.ingestion.validator import detect_column_types


CHART_TYPES = ["Bar", "Line", "Pie", "Scatter", "Histogram", "Box"]
ROW_COUNT_OPTION = "(Row Count)"
NONE_OPTION = "(None)"
BLUE_PALETTE = ["#3b82f6", "#60a5fa", "#2563eb", "#38bdf8", "#818cf8", "#1d4ed8"]


def _style_figure(fig: go.Figure, title: str, theme: str = "dark") -> go.Figure:
    """Apply consistent Dark or Light SaaS styling to a Plotly figure."""
    is_light = str(theme).lower() == "light"

    if is_light:
        template = "plotly_white"
        paper_bg = "#ffffff"
        plot_bg = "#f8fafc"
        title_color = "#0f172a"
        font_color = "#1e293b"
        grid_color = "#e2e8f0"
        zero_color = "#cbd5e1"
        legend_bg = "rgba(255, 255, 255, 0.9)"
        legend_border = "#cbd5e1"
    else:
        template = "plotly_dark"
        paper_bg = "#0f172a"
        plot_bg = "#111c33"
        title_color = "#f8fafc"
        font_color = "#e2e8f0"
        grid_color = "#1e293b"
        zero_color = "#334155"
        legend_bg = "rgba(15, 23, 42, 0.75)"
        legend_border = "#1e293b"

    fig.update_layout(
        title=dict(text=title, font=dict(color=title_color, size=16)),
        template=template,
        paper_bgcolor=paper_bg,
        plot_bgcolor=plot_bg,
        font=dict(color=font_color),
        margin=dict(l=40, r=25, t=55, b=40),
        legend=dict(
            bgcolor=legend_bg,
            bordercolor=legend_border,
            font=dict(color=font_color),
        ),
    )
    fig.update_xaxes(
        gridcolor=grid_color,
        zerolinecolor=zero_color,
        tickfont=dict(color=font_color),
        title_font=dict(color=title_color),
    )
    fig.update_yaxes(
        gridcolor=grid_color,
        zerolinecolor=zero_color,
        tickfont=dict(color=font_color),
        title_font=dict(color=title_color),
    )
    return fig


def _pick_best_categorical(df: pd.DataFrame, categorical_cols: list[str]) -> str | None:
    """Pick a categorical column with a readable number of unique categories (2..30)."""
    for col in categorical_cols:
        nunique = df[col].dropna().nunique()
        if 2 <= nunique <= 30:
            return col
    return categorical_cols[0] if categorical_cols else None


def _pick_best_numeric(df: pd.DataFrame, numeric_cols: list[str]) -> str | None:
    """Pick a numeric column, preferring non-ID columns with variation."""
    for col in numeric_cols:
        if "id" not in col.lower():
            return col
    return numeric_cols[0] if numeric_cols else None


def recommend_default_charts(
    df: pd.DataFrame,
    column_types: dict[str, list[str]] | None = None,
) -> dict:
    """Suggest suitable primary and secondary chart configurations for any dataset."""
    if column_types is None:
        column_types = detect_column_types(df)

    numeric_cols = [c for c in column_types["numeric"] if c in df.columns]
    categorical_cols = [c for c in column_types["categorical"] if c in df.columns]
    date_cols = [c for c in column_types["date"] if c in df.columns]

    best_cat = _pick_best_categorical(df, categorical_cols)
    best_num = _pick_best_numeric(df, numeric_cols)

    # Primary chart recommendation
    if date_cols and best_num:
        primary = {"chart_type": "Line", "x_col": date_cols[0], "y_col": best_num}
    elif best_cat and best_num:
        primary = {"chart_type": "Bar", "x_col": best_cat, "y_col": best_num}
    elif best_num:
        primary = {"chart_type": "Histogram", "x_col": best_num, "y_col": NONE_OPTION}
    elif best_cat:
        primary = {"chart_type": "Bar", "x_col": best_cat, "y_col": ROW_COUNT_OPTION}
    else:
        primary = {"chart_type": "Bar", "x_col": None, "y_col": ROW_COUNT_OPTION}

    # Secondary chart recommendation
    if best_cat and best_num:
        second_cat = next((c for c in categorical_cols if c != best_cat and 2 <= df[c].dropna().nunique() <= 12), None)
        if second_cat:
            secondary = {"chart_type": "Pie", "x_col": second_cat, "y_col": ROW_COUNT_OPTION}
        else:
            secondary = {"chart_type": "Histogram", "x_col": best_num, "y_col": NONE_OPTION}
    elif len(numeric_cols) >= 2:
        secondary = {"chart_type": "Scatter", "x_col": numeric_cols[0], "y_col": numeric_cols[1]}
    elif best_num:
        secondary = {"chart_type": "Box", "x_col": NONE_OPTION, "y_col": best_num}
    elif best_cat:
        second_cat = next((c for c in categorical_cols if c != best_cat), best_cat)
        secondary = {"chart_type": "Pie", "x_col": second_cat, "y_col": ROW_COUNT_OPTION}
    else:
        secondary = {"chart_type": "Histogram", "x_col": None, "y_col": NONE_OPTION}

    return {"primary": primary, "secondary": secondary}


def create_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str | None = None,
    y_col: str | None = None,
    column_types: dict[str, list[str]] | None = None,
    aggregation: str = "sum",
    theme: str = "dark",
) -> tuple[go.Figure | None, str | None]:
    """Generate a Plotly figure or return (None, explanation) if columns are unsuitable."""
    if df is None or df.empty:
        return None, "No data is available to plot (0 matching rows)."

    if chart_type not in CHART_TYPES:
        return None, f"Unsupported chart type '{chart_type}'."

    if column_types is None:
        column_types = detect_column_types(df)

    numeric_set = set(column_types["numeric"])
    date_set = set(column_types["date"])
    agg_func = "mean" if aggregation == "mean" else "sum"
    agg_label = "Average" if agg_func == "mean" else "Total"

    if x_col == NONE_OPTION:
        x_col = None
    if y_col == NONE_OPTION:
        y_col = None

    # --- BAR CHART ---
    if chart_type == "Bar":
        if not x_col or x_col not in df.columns:
            return None, "Please select an X-axis column to build a Bar chart."

        if y_col is None or y_col == ROW_COUNT_OPTION:
            if x_col in numeric_set and df[x_col].dropna().nunique() > 25:
                return None, (
                    f"'{x_col}' has many unique numeric values. Choose a categorical column "
                    "for Bar chart counts, or switch to a Histogram."
                )
            counts = df[x_col].dropna().astype(str).value_counts().head(15).reset_index()
            counts.columns = [x_col, "Count"]
            if counts.empty:
                return None, f"Column '{x_col}' contains only missing values."
            fig = px.bar(
                counts,
                x=x_col,
                y="Count",
                color_discrete_sequence=BLUE_PALETTE,
            )
            return _style_figure(fig, f"Record Count by {x_col} (Top {len(counts)})", theme=theme), None

        if y_col not in numeric_set:
            return None, (
                f"Bar chart Y-axis '{y_col}' must be numeric, or choose '{ROW_COUNT_OPTION}'."
            )

        clean = df[[x_col, y_col]].dropna()
        if clean.empty:
            return None, f"No valid pairs remain after removing missing values in '{x_col}' and '{y_col}'."

        grouped = (
            clean.groupby(x_col, as_index=False)[y_col]
            .agg(agg_func)
            .sort_values(by=y_col, ascending=False)
            .head(15)
        )
        fig = px.bar(
            grouped,
            x=x_col,
            y=y_col,
            color_discrete_sequence=BLUE_PALETTE,
        )
        return _style_figure(fig, f"{agg_label} {y_col} by {x_col} (Top {len(grouped)})", theme=theme), None

    # --- LINE CHART ---
    if chart_type == "Line":
        if not x_col or x_col not in df.columns:
            return None, "Please select an X-axis column (ideally a Date or Numeric column) for a Line chart."

        if y_col is None or y_col == ROW_COUNT_OPTION:
            clean = df[[x_col]].dropna().copy()
            if clean.empty:
                return None, f"Column '{x_col}' has only missing values."
            if x_col in date_set:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    clean["_parsed_date"] = pd.to_datetime(clean[x_col], errors="coerce", format="mixed")
                clean = clean.dropna(subset=["_parsed_date"])
                grouped = clean.groupby("_parsed_date").size().reset_index(name="Record Count").sort_values("_parsed_date")
                fig = px.line(grouped, x="_parsed_date", y="Record Count", markers=True, color_discrete_sequence=BLUE_PALETTE)
                fig.update_xaxes(title_text=x_col)
                return _style_figure(fig, f"Record Count Over {x_col}", theme=theme), None
            if x_col not in numeric_set and clean[x_col].nunique() > 40:
                return None, (
                    f"'{x_col}' has {clean[x_col].nunique()} unordered categories. "
                    "Line charts work best with date columns or numeric sequences."
                )
            grouped = clean.groupby(x_col).size().reset_index(name="Record Count").sort_values(x_col)
            fig = px.line(grouped, x=x_col, y="Record Count", markers=True, color_discrete_sequence=BLUE_PALETTE)
            return _style_figure(fig, f"Record Count by {x_col}", theme=theme), None

        if y_col not in numeric_set:
            return None, f"Line chart Y-axis '{y_col}' must be a numeric column, or choose '{ROW_COUNT_OPTION}'."

        clean = df[[x_col, y_col]].dropna().copy()
        if clean.empty:
            return None, f"No valid rows remain after removing missing values in '{x_col}' and '{y_col}'."

        if x_col in date_set:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                clean["_parsed_date"] = pd.to_datetime(clean[x_col], errors="coerce", format="mixed")
            clean = clean.dropna(subset=["_parsed_date"])
            if clean.empty:
                return None, f"Could not parse valid dates in '{x_col}'."
            grouped = (
                clean.groupby("_parsed_date", as_index=False)[y_col]
                .agg(agg_func)
                .sort_values("_parsed_date")
            )
            fig = px.line(grouped, x="_parsed_date", y=y_col, markers=True, color_discrete_sequence=BLUE_PALETTE)
            fig.update_xaxes(title_text=x_col)
            return _style_figure(fig, f"{agg_label} {y_col} Over {x_col}", theme=theme), None

        if x_col not in numeric_set and clean[x_col].nunique() > 40:
            return None, (
                f"'{x_col}' has too many unordered text categories ({clean[x_col].nunique()}). "
                "Try a Bar chart for categorical comparisons."
            )

        grouped = clean.groupby(x_col, as_index=False)[y_col].agg(agg_func).sort_values(x_col)
        fig = px.line(grouped, x=x_col, y=y_col, markers=True, color_discrete_sequence=BLUE_PALETTE)
        return _style_figure(fig, f"{agg_label} {y_col} by {x_col}", theme=theme), None

    # --- PIE CHART ---
    if chart_type == "Pie":
        if not x_col or x_col not in df.columns:
            return None, "Please select a categorical column for the Pie chart slices."

        if x_col in numeric_set and df[x_col].dropna().nunique() > 20:
            return None, (
                f"'{x_col}' is a continuous numeric column. Pie charts work best with categorical columns."
            )

        if y_col is None or y_col == ROW_COUNT_OPTION:
            counts = df[x_col].dropna().astype(str).value_counts().head(10).reset_index()
            counts.columns = [x_col, "Count"]
            if counts.empty:
                return None, f"Column '{x_col}' contains only missing values."
            fig = px.pie(counts, names=x_col, values="Count", color_discrete_sequence=BLUE_PALETTE, hole=0.35)
            return _style_figure(fig, f"Share of Records by {x_col}", theme=theme), None

        if y_col not in numeric_set:
            return None, f"Pie chart value column '{y_col}' must be numeric, or choose '{ROW_COUNT_OPTION}'."

        clean = df[[x_col, y_col]].dropna()
        if clean.empty:
            return None, f"No valid values remain for '{x_col}' and '{y_col}'."

        grouped = clean.groupby(x_col, as_index=False)[y_col].sum().sort_values(y_col, ascending=False).head(10)
        if (grouped[y_col] < 0).any():
            return None, (
                f"Pie charts cannot display negative values (found in '{y_col}'). "
                "Use a Bar chart instead."
            )
        if float(grouped[y_col].sum()) <= 0:
            return None, f"Sum of '{y_col}' must be greater than zero for a Pie chart."

        fig = px.pie(grouped, names=x_col, values=y_col, color_discrete_sequence=BLUE_PALETTE, hole=0.35)
        return _style_figure(fig, f"Share of {y_col} by {x_col}", theme=theme), None

    # --- SCATTER PLOT ---
    if chart_type == "Scatter":
        if not x_col or not y_col or y_col == ROW_COUNT_OPTION:
            return None, "Scatter plots require selecting numeric columns for both X-axis and Y-axis."
        if x_col not in numeric_set or y_col not in numeric_set:
            return None, (
                f"Scatter plots require numeric columns on both axes ('{x_col}' and '{y_col}' must both be numeric)."
            )
        clean = df[[x_col, y_col]].dropna()
        if clean.empty:
            return None, f"No valid numeric pairs exist for '{x_col}' and '{y_col}'."
        fig = px.scatter(clean, x=x_col, y=y_col, opacity=0.8, color_discrete_sequence=BLUE_PALETTE)
        return _style_figure(fig, f"{y_col} vs {x_col}", theme=theme), None

    # --- HISTOGRAM ---
    if chart_type == "Histogram":
        target_col = x_col if x_col in df.columns else (y_col if y_col in df.columns else None)
        if not target_col:
            return None, "Please select a column on the X-axis to plot its distribution."
        clean = df[[target_col]].dropna()
        if clean.empty:
            return None, f"Column '{target_col}' contains only missing values."
        if target_col not in numeric_set and clean[target_col].nunique() > 30:
            return None, (
                f"'{target_col}' has {clean[target_col].nunique()} text values. "
                "Histograms work best for numeric columns or categories with at most 30 unique values."
            )
        fig = px.histogram(clean, x=target_col, nbins=25, color_discrete_sequence=BLUE_PALETTE)
        return _style_figure(fig, f"Distribution of {target_col}", theme=theme), None

    # --- BOX PLOT ---
    if chart_type == "Box":
        numeric_axis = y_col if (y_col and y_col in numeric_set) else (x_col if (x_col and x_col in numeric_set) else None)
        if not numeric_axis:
            return None, "Box plots require at least one numeric column on Y-axis (or X-axis)."

        group_col = x_col if (x_col and x_col != numeric_axis and x_col not in numeric_set and df[x_col].dropna().nunique() <= 20) else None
        cols_needed = [numeric_axis] + ([group_col] if group_col else [])
        clean = df[cols_needed].dropna()
        if clean.empty:
            return None, f"Column '{numeric_axis}' contains only missing values."

        if group_col:
            fig = px.box(clean, x=group_col, y=numeric_axis, color_discrete_sequence=BLUE_PALETTE)
            return _style_figure(fig, f"{numeric_axis} Spread by {group_col}", theme=theme), None

        fig = px.box(clean, y=numeric_axis, color_discrete_sequence=BLUE_PALETTE)
        return _style_figure(fig, f"{numeric_axis} Spread & Quartiles", theme=theme), None

    return None, "Unable to generate chart for the selected configuration."


def create_anomaly_chart(
    annotated_df: pd.DataFrame,
    column: str,
    bounds: dict | None = None,
    method: str = "IQR",
    theme: str = "dark",
) -> go.Figure | None:
    """Create a scatter chart highlighting Normal vs. Anomalous values and bounds."""
    if annotated_df is None or annotated_df.empty:
        return None

    fig = px.scatter(
        annotated_df,
        x="Row Index",
        y=column,
        color="Status",
        color_discrete_map={"Normal": "#3b82f6", "Anomaly": "#f59e0b"},
        opacity=0.85,
    )

    if bounds:
        lower = bounds.get("lower")
        upper = bounds.get("upper")
        if lower is not None:
            fig.add_hline(
                y=lower,
                line_dash="dash",
                line_color="#60a5fa",
                annotation_text=f"Lower ({lower:,.2f})",
                annotation_position="bottom right",
            )
        if upper is not None:
            fig.add_hline(
                y=upper,
                line_dash="dash",
                line_color="#ef4444",
                annotation_text=f"Upper ({upper:,.2f})",
                annotation_position="top right",
            )

    return _style_figure(fig, f"{column} — Normal vs. Unusual Values ({method})", theme=theme)
