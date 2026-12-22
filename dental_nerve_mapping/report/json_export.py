"""
JSON Report Export Module.

This module provides the :class:`JsonExporter`, a reusable component that
serialises a :class:`~dental_nerve_mapping.core.results.PipelineResult`
clinical report to a UTF-8 encoded JSON file.

The exporter delegates the report-dictionary construction to the
:class:`~dental_nerve_mapping.report.report_builder.ReportBuilder` and is
responsible only for the file-level concerns: creating parent directories,
pretty-printing with a four-space indent, and writing UTF-8 encoded JSON.

This module contains **no** Flask code, **no** reportlab code and performs
**no** PDF generation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dental_nerve_mapping.report.report_builder import ReportBuilder


class JsonExporter:
    """Export a pipeline result to a UTF-8 encoded JSON report file.

    The exporter builds the report dictionary using :class:`ReportBuilder`
    and writes it to the requested output path. If the parent directory does
    not exist, it is created automatically.

    Typical usage::

        exporter = JsonExporter()
        saved_path = exporter.export(result, "output/report.json")
    """

    def __init__(self) -> None:
        """Initialise the JSON exporter.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self._builder = ReportBuilder()

    def export(
        self,
        result: Any,
        output_path: str,
    ) -> str:
        """Build and write a JSON report for the given pipeline result.

        Parameters
        ----------
        result : Any
            A :class:`~dental_nerve_mapping.core.results.PipelineResult`
            object (or any object with the same expected attributes) whose
            report dictionary should be serialised.
        output_path : str
            The destination file path for the JSON report. Parent directories
            will be created if they do not already exist.

        Returns
        -------
        str
            The absolute path of the saved JSON file.

        Raises
        ------
        OSError
            If the file cannot be written to the given path.
        """
        report: dict = self._builder.build(result)
        destination: Path = Path(output_path)

        destination.parent.mkdir(parents=True, exist_ok=True)

        with destination.open("w", encoding="utf-8") as handle:
            json.dump(
                report,
                handle,
                indent=4,
                ensure_ascii=False,
            )

        return str(destination)


if __name__ == "__main__":
    """Run a minimal demonstration of the JSON exporter.

    This block constructs a tiny fake ``PipelineResult`` using
    :class:`types.SimpleNamespace`, exports it to ``output/report.json``
    and prints a confirmation message.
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

    exporter = JsonExporter()
    exporter.export(fake_result, "output/report.json")

    print("JSON exported successfully.")
