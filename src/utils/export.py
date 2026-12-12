"""Helpers for exporting analysis results to CSV and PDF executive reports."""

from datetime import datetime, timezone
from io import BytesIO
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.analytics.anomaly_detector import ANOMALY_DISCLAIMER
from src.analytics.kpi_engine import format_kpi_number


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame into UTF-8 CSV bytes suitable for Streamlit download buttons."""
    if df is None:
        return b""
    return df.to_csv(index=False).encode("utf-8")


def _safe_text(value) -> str:
    """Escape text for ReportLab Paragraph XML markup."""
    return escape(str(value if value is not None else "—"))


def _styled_table(data: list[list[str]], col_widths: list[float] | None = None) -> Table:
    """Create a clean, navy-accented ReportLab table."""
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 7),
                ("TOPPADDING", (0, 0), (-1, 0), 7),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1E293B")),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 1), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
            ]
        )
    )
    return table


def generate_pdf_report(
    dataset_name: str,
    kpis: dict,
    profile: dict | None = None,
    insights_result: dict | None = None,
    anomaly_summaries: list[dict] | None = None,
    query_history: list[dict] | None = None,
) -> bytes:
    """Build an executive PDF report from verified Pandas calculations and optional insights."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="InsightFlow AI Executive Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "InsightTitle",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "InsightSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#2563EB"),
        spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "InsightSection",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "InsightBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=4,
    )
    cell_style = ParagraphStyle(
        "InsightCell",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1E293B"),
    )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    elements = [
        Paragraph("InsightFlow AI — Executive Analytics Report", title_style),
        Paragraph(
            f"Dataset: {_safe_text(dataset_name)} &nbsp;|&nbsp; Generated: {_safe_text(generated_at)}",
            subtitle_style,
        ),
    ]

    # 1. Dataset Overview & Dashboard KPIs
    elements.append(Paragraph("1. Dataset Overview & Key Metrics", section_style))
    overview_rows = [
        ["Metric", "Value", "Metric", "Value"],
        [
            "Total Records",
            f"{kpis.get('total_records', 0):,}",
            "Total Columns",
            f"{kpis.get('total_columns', 0):,}",
        ],
        [
            "Numeric Columns",
            f"{kpis.get('numeric_column_count', 0):,}",
            "Categorical Columns",
            f"{kpis.get('categorical_column_count', 0):,}",
        ],
        [
            "Missing Values",
            f"{kpis.get('missing_values', 0):,}",
            "Duplicate Records",
            f"{kpis.get('duplicate_records', 0):,}",
        ],
    ]
    elements.append(_styled_table(overview_rows, col_widths=[1.7 * inch, 1.8 * inch, 1.7 * inch, 1.9 * inch]))
    elements.append(Spacer(1, 8))

    # 2. Key Statistical Summaries
    elements.append(Paragraph("2. Key Statistical Summaries", section_style))
    numeric_kpis = kpis.get("numeric_kpis") or []
    if numeric_kpis:
        num_table = [["Column", "Valid", "Sum", "Average", "Min", "Max"]]
        for item in numeric_kpis[:12]:
            sum_txt = format_kpi_number(item["sum"]) if item.get("sum_appropriate") else "— (ID)"
            num_table.append(
                [
                    Paragraph(_safe_text(item["column"]), cell_style),
                    f"{item.get('count', 0):,}",
                    sum_txt,
                    format_kpi_number(item.get("average")),
                    format_kpi_number(item.get("min")),
                    format_kpi_number(item.get("max")),
                ]
            )
        elements.append(
            _styled_table(
                num_table,
                col_widths=[1.8 * inch, 0.7 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch],
            )
        )
        elements.append(Spacer(1, 6))
    else:
        elements.append(Paragraph("No numeric columns were detected in this dataset.", body_style))

    cat_kpis = kpis.get("categorical_kpis") or []
    if cat_kpis:
        cat_table = [["Categorical Column", "Unique Values", "Most Frequent Value", "Top Share"]]
        for item in cat_kpis[:10]:
            cat_table.append(
                [
                    Paragraph(_safe_text(item["column"]), cell_style),
                    str(item.get("unique_count", 0)),
                    Paragraph(_safe_text(item.get("most_frequent", "—")), cell_style),
                    f"{item.get('top_count', 0):,} ({item.get('top_share_pct', 0.0)}%)",
                ]
            )
        elements.append(
            _styled_table(cat_table, col_widths=[1.9 * inch, 1.1 * inch, 2.5 * inch, 1.6 * inch])
        )
        elements.append(Spacer(1, 6))

    date_kpis = kpis.get("date_kpis") or []
    if date_kpis:
        date_table = [["Date Column", "Valid Dates", "Earliest", "Latest", "Span (Days)"]]
        for item in date_kpis[:6]:
            date_table.append(
                [
                    Paragraph(_safe_text(item["column"]), cell_style),
                    f"{item.get('valid_count', 0):,}",
                    str(item.get("min_date", "—")),
                    str(item.get("max_date", "—")),
                    f"{item.get('span_days', 0):,}",
                ]
            )
        elements.append(
            _styled_table(date_table, col_widths=[1.8 * inch, 1.1 * inch, 1.4 * inch, 1.4 * inch, 1.4 * inch])
        )

    # 3. AI-Generated Insights (when available)
    elements.append(Paragraph("3. Automated AI Insights", section_style))
    if insights_result and insights_result.get("available") and insights_result.get("insights"):
        ins = insights_result["insights"]
        elements.append(
            Paragraph(f"<b>Executive Summary:</b> {_safe_text(ins.get('executive_summary', ''))}", body_style)
        )
        for label, key in [
            ("Key Findings", "key_findings"),
            ("Positive Trends", "positive_trends"),
            ("Areas of Concern", "areas_of_concern"),
            ("Suggested Actions", "suggested_actions"),
        ]:
            items = ins.get(key) or []
            if items:
                elements.append(Paragraph(f"<b>{label}:</b>", body_style))
                for bullet in items:
                    elements.append(Paragraph(f"• {_safe_text(bullet)}", body_style))
    else:
        elements.append(
            Paragraph(
                "Automated AI insights were not generated for this session (or Gemini API was unavailable). "
                "All metrics in this report reflect verified local Pandas calculations.",
                body_style,
            )
        )

    # 4. Anomaly Detection Summary (when available)
    elements.append(Paragraph("4. Anomaly Detection Summary", section_style))
    if anomaly_summaries:
        anom_table = [["Column", "Method", "Analyzed", "Anomalies", "Rate %", "Lower", "Upper"]]
        for row in anomaly_summaries[:10]:
            anom_table.append(
                [
                    Paragraph(_safe_text(row.get("Column")), cell_style),
                    str(row.get("Method", "IQR")),
                    f"{row.get('Records Analyzed', 0):,}",
                    f"{row.get('Anomalies', 0):,}",
                    f"{row.get('Anomaly %', 0.0):.2f}%",
                    format_kpi_number(row.get("Lower Bound")),
                    format_kpi_number(row.get("Upper Bound")),
                ]
            )
        elements.append(
            _styled_table(
                anom_table,
                col_widths=[1.5 * inch, 0.75 * inch, 0.85 * inch, 0.85 * inch, 0.75 * inch, 1.2 * inch, 1.2 * inch],
            )
        )
        elements.append(Spacer(1, 4))
        elements.append(Paragraph(f"<i>Note: {_safe_text(ANOMALY_DISCLAIMER)}</i>", body_style))
    else:
        elements.append(Paragraph("No numeric anomaly summary is available for this dataset.", body_style))

    # 5. Recent AI Analyst Query History (when available)
    if query_history:
        elements.append(Paragraph("5. Recent AI Analyst Queries", section_style))
        q_table = [["Timestamp", "Operation", "Status", "Question & Summary"]]
        for q_row in query_history[:8]:
            q_text = f"{q_row.get('question', '')} — {q_row.get('result_summary', '')}"
            q_table.append(
                [
                    Paragraph(_safe_text(q_row.get("timestamp", "")), cell_style),
                    Paragraph(_safe_text(q_row.get("operation", "")), cell_style),
                    Paragraph(_safe_text(q_row.get("status", "")), cell_style),
                    Paragraph(_safe_text(q_text[:180]), cell_style),
                ]
            )
        elements.append(_styled_table(q_table, col_widths=[1.35 * inch, 1.15 * inch, 0.8 * inch, 3.8 * inch]))

    # 6. Important Data Limitations
    elements.append(Paragraph("6. Important Data Limitations", section_style))
    limitations = [
        f"Missing values detected: {kpis.get('missing_values', 0):,} empty cell(s) across the dataset.",
        f"Exact duplicate records detected: {kpis.get('duplicate_records', 0):,}.",
        "Statistical summaries and anomaly thresholds exclude missing (NaN) values.",
        "Correlation or trend observations do not establish causation.",
    ]
    if insights_result and insights_result.get("available") and insights_result.get("insights"):
        for lim in insights_result["insights"].get("data_limitations") or []:
            limitations.append(str(lim))
    if profile and not profile.get("possible_date_columns"):
        limitations.append("No date columns were detected; time-series analysis is unavailable.")

    for lim in limitations:
        elements.append(Paragraph(f"• {_safe_text(lim)}", body_style))

    doc.build(elements)
    return buffer.getvalue()
