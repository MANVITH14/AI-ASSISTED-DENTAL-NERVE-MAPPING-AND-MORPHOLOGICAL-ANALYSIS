"""
PDF Report Generation Module.

This module provides the :class:`PdfReport`, a reusable component that renders
a clinical report dictionary into a professional PDF document using
`reportlab.platypus` only.

The report dictionary is produced by the
:class:`~dental_nerve_mapping.report.report_builder.ReportBuilder`. This module
uses only the low-level platypus flowables (``SimpleDocTemplate``,
``Paragraph``, ``Spacer``, ``Table`` and ``TableStyle``) and the sample style
sheet from ``reportlab.lib.styles``.

This module contains **no** Flask code and embeds **no** images.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from dental_nerve_mapping.report.report_builder import ReportBuilder


class PdfReport:
    """Generate a professional PDF report from a pipeline result.

    The class builds the report dictionary using :class:`ReportBuilder` and
    renders it as a structured, multi-section PDF document. Output folders are
    created automatically if they do not exist.

    Typical usage::

        pdf = PdfReport()
        saved_path = pdf.export(result, "output/report.pdf")
    """

    #: Background colour used for every table header row (grey).
    _HEADER_BACKGROUND: colors.Color = colors.grey

    #: Foreground (text) colour for header rows.
    _HEADER_TEXT: colors.Color = colors.white

    def __init__(self) -> None:
        """Initialise the PDF report generator.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self._builder = ReportBuilder()
        self._styles = getSampleStyleSheet()

    def export(
        self,
        result: Any,
        output_path: str,
    ) -> str:
        """Build and write a PDF report for a pipeline result.

        Parameters
        ----------
        result : Any
            A :class:`~dental_nerve_mapping.core.results.PipelineResult`
            object (or any object with the same expected attributes) whose
            report should be rendered.
        output_path : str
            The destination file path for the PDF report. Parent directories
            will be created if they do not already exist.

        Returns
        -------
        str
            The absolute path of the saved PDF file.

        Raises
        ------
        OSError
            If the file cannot be written to the given path.
        """
        report: dict = self._builder.build(result)
        destination: Path = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(
            str(destination),
            pagesize=A4,
            rightMargin=0.75 * inch,
            leftMargin=0.75 * inch,
            topMargin=0.75 * inch,
            bottomMargin=0.75 * inch,
            title="AI-Assisted Dental Nerve Mapping and Morphological Analysis",
        )

        story: List[Any] = self._build_story(report)
        doc.build(story)

        return str(destination)

    # ------------------------------------------------------------------
    # Story assembly
    # ------------------------------------------------------------------
    def _build_story(self, report: Dict[str, Any]) -> List[Any]:
        """Assemble the full list of reportlab flowables.

        Parameters
        ----------
        report : Dict[str, Any]
            The report dictionary produced by :class:`ReportBuilder`.

        Returns
        -------
        List[Any]
            A flat list of reportlab flowables (paragraphs, spacers, tables).
        """
        story: List[Any] = []

        story.append(Paragraph(self._title_text(), self._title_style()))
        story.append(Spacer(1, 0.2 * inch))

        story.append(Paragraph("Generated Timestamp", self._heading_style()))
        story.append(
            Paragraph(
                self._safe(report.get("generated_at", "")),
                self._body_style(),
            )
        )
        story.append(Spacer(1, 0.2 * inch))

        story.append(Paragraph("Pipeline Status", self._heading_style()))
        story.append(
            self._key_value_table(report.get("pipeline_status", {}))
        )
        story.append(Spacer(1, 0.25 * inch))

        story.append(Paragraph("Detection Summary", self._heading_style()))
        story.append(
            self._key_value_table(report.get("detection_summary", {}))
        )
        story.append(Spacer(1, 0.25 * inch))

        story.append(Paragraph("Measurement", self._heading_style()))
        story.append(
            self._key_value_table(report.get("measurement", {}))
        )
        story.append(Spacer(1, 0.25 * inch))

        story.append(Paragraph("Morphological Metrics", self._heading_style()))
        story.extend(self._morphology_tables(report.get("morphology", [])))
        story.append(Spacer(1, 0.25 * inch))

        story.append(Paragraph("Clinical Summary", self._heading_style()))
        story.append(
            self._key_value_table(report.get("clinical_summary", {}))
        )
        story.append(Spacer(1, 0.25 * inch))

        story.append(Paragraph("Measurement Disclaimer", self._heading_style()))
        scale = report.get("scale", {})
        disclaimer = scale.get("disclaimer", "")
        if disclaimer:
            story.append(
                Paragraph(self._safe(disclaimer), self._body_style())
            )
        else:
            story.append(
                Paragraph("No measurement disclaimer available.", self._body_style())
            )

        return story

    def _morphology_tables(self, morphology: List[Any]) -> List[Any]:
        """Build heading and table flowables for each nerve path.

        Parameters
        ----------
        morphology : List[Any]
            The list of per-path metric dictionaries from the report.

        Returns
        -------
        List[Any]
            Flowables (paragraphs and tables) for all nerve paths.
        """
        flowables: List[Any] = []

        for index, path_metrics in enumerate(morphology, start=1):
            flowables.append(
                Paragraph(f"Nerve Path {index}", self._subheading_style())
            )
            flowables.append(
                self._key_value_table(path_metrics if isinstance(path_metrics, dict) else {})
            )
            flowables.append(Spacer(1, 0.2 * inch))

        if not morphology:
            flowables.append(
                Paragraph("No morphological metrics available.", self._body_style())
            )

        return flowables

    # ------------------------------------------------------------------
    # Table & style helpers
    # ------------------------------------------------------------------
    def _key_value_table(self, data: Dict[str, Any]) -> Table:
        """Create a two-column ``Metric | Value`` table.

        Parameters
        ----------
        data : Dict[str, Any]
            The key/value data to render.

        Returns
        -------
        Table
            A reportlab table with a grey, centred header, grid and padding.
        """
        rows: List[List[str]] = [["Metric", "Value"]]
        for key, value in data.items():
            rows.append([self._safe(str(key)), self._safe(str(value))])

        return self._styled_table(rows)

    def _styled_table(self, rows: List[List[str]]) -> Table:
        """Apply consistent styling to a two-column table.

        Parameters
        ----------
        rows : List[List[str]]
            The table body rows, including the header row.

        Returns
        -------
        Table
            A table styled with a grey header, grid, centred header and
            cell padding.
        """
        table = Table(rows, colWidths=[3.0 * inch, 3.5 * inch])

        style = TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), self._HEADER_BACKGROUND),
                ("TEXTCOLOR", (0, 0), (-1, 0), self._HEADER_TEXT),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 10),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
        table.setStyle(style)
        return table

    # ------------------------------------------------------------------
    # Style & text helpers
    # ------------------------------------------------------------------
    def _title_text(self) -> str:
        """Return the report title text.

        Returns
        -------
        str
            The full project title.
        """
        return "AI-Assisted Dental Nerve Mapping and Morphological Analysis"

    def _title_style(self) -> ParagraphStyle:
        """Return the style used for the report title.

        Returns
        -------
        ParagraphStyle
            A large, centred, bold headline style.
        """
        return ParagraphStyle(
            "ReportTitle",
            parent=self._styles["Title"],
            fontSize=16,
            leading=20,
            alignment=1,
            spaceAfter=12,
        )

    def _heading_style(self) -> ParagraphStyle:
        """Return the style used for section headings.

        Returns
        -------
        ParagraphStyle
            A medium-sized, bold section heading style.
        """
        return ParagraphStyle(
            "ReportHeading",
            parent=self._styles["Heading2"],
            fontSize=13,
            leading=16,
            spaceBefore=6,
            spaceAfter=6,
        )

    def _subheading_style(self) -> ParagraphStyle:
        """Return the style used for nerve-path sub-headings.

        Returns
        -------
        ParagraphStyle
            A bold, slightly smaller sub-heading style.
        """
        return ParagraphStyle(
            "ReportSubheading",
            parent=self._styles["Heading3"],
            fontSize=11,
            leading=14,
            spaceBefore=4,
            spaceAfter=4,
        )

    def _body_style(self) -> ParagraphStyle:
        """Return the style used for body paragraphs.

        Returns
        -------
        ParagraphStyle
            A plain body-text style.
        """
        return ParagraphStyle(
            "ReportBody",
            parent=self._styles["BodyText"],
            fontSize=10,
            leading=13,
        )

    def _safe(self, value: str) -> str:
        """Escape a string for safe rendering inside a Paragraph.

        Parameters
        ----------
        value : str
            The raw string value.

        Returns
        -------
        str
            A string with XML-sensitive characters escaped.
        """
        return value.replace("&", "&amp;").replace("<", "<").replace(">", ">")


if __name__ == "__main__":
    """Run a minimal demonstration of the PDF report generator.

    This block constructs a tiny fake ``PipelineResult`` using
    :class:`types.SimpleNamespace`, exports it to ``output/report.pdf`` and
    prints a confirmation message.
    """
    from types import SimpleNamespace

    fake_result = SimpleNamespace(
        success=True,
        message="Pipeline completed successfully.",
        detection_summary={"canal": 1, "tooth": 2},
        morphology=[],
        distance={"distance_pixels": 12.34},
        measurement_available=True,
        measurement_reason="",
    )

    pdf = PdfReport()
    pdf.export(fake_result, "output/report.pdf")

    print("PDF exported successfully.")
