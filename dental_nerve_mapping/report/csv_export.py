"""
CSV Report Export Module.

This module provides the :class:`CsvExporter`, a reusable component that
flattens a clinical report dictionary into a two-column (``key,value``) CSV
file. The report dictionary is produced by the
:class:`~dental_nerve_mapping.report.report_builder.ReportBuilder`.

Nested dictionaries are flattened using dot notation, and morphology metrics
are written with an index prefix (e.g. ``morphology.0.Canal Length (mm)``).

This module contains **no** Flask code, **no** pandas, and performs **no** PDF
generation.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dental_nerve_mapping.report.report_builder import ReportBuilder


class CsvExporter:
    """Export a pipeline result to a flattened UTF-8 CSV report file.

    The exporter builds the report dictionary using :class:`ReportBuilder`
    and writes it as a two-column CSV file whose rows follow the form
    ``flattened.key,value``. If the parent directory does not exist, it is
    created automatically.

    Typical usage::

        exporter = CsvExporter()
        saved_path = exporter.export(result, "output/report.csv")
    """

    def __init__(self) -> None:
        """Initialise the CSV exporter.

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
        """Build and write a flattened CSV report for a pipeline result.

        Parameters
        ----------
        result : Any
            A :class:`~dental_nerve_mapping.core.results.PipelineResult`
            object (or any object with the same expected attributes) whose
            report should be serialised.
        output_path : str
            The destination file path for the CSV report. Parent directories
            will be created if they do not already exist.

        Returns
        -------
        str
            The absolute path of the saved CSV file.

        Raises
        ------
        OSError
            If the file cannot be written to the given path.
        """
        report: dict = self._builder.build(result)
        rows: List[Tuple[str, str]] = self._flatten(report)

        destination: Path = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["key", "value"])
            writer.writerows(rows)

        return str(destination)

    def _flatten(
        self,
        data: Dict[str, Any],
        parent: str = "",
    ) -> List[Tuple[str, str]]:
        """Flatten a nested dictionary into ``(key, value)`` rows.

        Parameters
        ----------
        data : Dict[str, Any]
            The (possibly nested) dictionary to flatten.
        parent : str
            The dot-notation prefix accumulated from ancestor keys.

        Returns
        -------
        List[Tuple[str, str]]
            A list of ``(key, value)`` tuples where the key is a dot-notation
            path and the value is a flat, stringified scalar.
        """
        rows: List[Tuple[str, str]] = []

        for raw_key, value in data.items():
            key = self._join_key(parent, str(raw_key))

            if isinstance(value, dict):
                rows.extend(self._flatten(value, key))
            elif isinstance(value, (list, tuple)):
                rows.extend(self._flatten_list(value, key))
            else:
                rows.append((key, self._stringify(value)))

        return rows

    def _flatten_list(
        self,
        items: Any,
        parent: str,
    ) -> List[Tuple[str, str]]:
        """Flatten a list of dictionaries into dot-indexed rows.

        Parameters
        ----------
        items : Any
            A list of values, typically dictionaries such as morphology
            metrics.
        parent : str
            The dot-notation prefix for this list.

        Returns
        -------
        List[Tuple[str, str]]
            A list of ``(key, value)`` tuples with indexes, e.g.
            ``morphology.0.Canal Length (mm)``.
        """
        rows: List[Tuple[str, str]] = []

        for index, item in enumerate(items):
            prefix = f"{parent}.{index}"
            if isinstance(item, dict):
                rows.extend(self._flatten(item, prefix))
            else:
                rows.append((prefix, self._stringify(item)))

        return rows

    def _join_key(self, parent: str, key: str) -> str:
        """Join a parent prefix and a child key using a dot separator.

        Parameters
        ----------
        parent : str
            The parent dot-notation prefix (may be empty).
        key : str
            The child key to append.

        Returns
        -------
        str
            The combined dot-notation key.
        """
        if parent:
            return f"{parent}.{key}"
        return key

    def _stringify(self, value: Any) -> str:
        """Convert a scalar value to its CSV string representation.

        Parameters
        ----------
        value : Any
            The value to convert. Booleans are lowercased, ``None`` becomes
            an empty string, and all other values are stringified.

        Returns
        -------
        str
            The string representation of the value.
        """
        if value is None:
            return ""
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)


if __name__ == "__main__":
    """Run a minimal demonstration of the CSV exporter.

    This block constructs a tiny fake ``PipelineResult`` using
    :class:`types.SimpleNamespace`, exports it to ``output/report.csv`` and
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

    exporter = CsvExporter()
    exporter.export(fake_result, "output/report.csv")

    print("CSV exported successfully.")
