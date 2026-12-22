"""
Report Builder Module.

This module provides a reusable :class:`ReportBuilder` that transforms a
:class:`~dental_nerve_mapping.core.results.PipelineResult` object into a
clean, serialisable Python dictionary suitable for downstream consumers
such as PDF export, JSON export, CSV export and REST API responses.

It intentionally contains **no** Flask, reportlab, or PDF-generation logic.
Its sole responsibility is to build a plain, JSON-friendly dictionary that
represents the clinical outcome of the dental nerve mapping pipeline.
"""

from __future__ import annotations

from datetime import datetime
from numbers import Number
from typing import Any, Dict, List

from dental_nerve_mapping.core.results import PipelineResult


class ReportBuilder:
    """Build a serialisable clinical report from a pipeline result.

    The builder extracts the relevant clinical information from a
    :class:`PipelineResult`, normalises numeric values (rounding to two
    decimal places and converting confidence scores to percentages),
    removes internal-only fields, and renames metrics to human-friendly
    labels. The resulting dictionary is deliberately free of NumPy arrays,
    dataclass instances and other non-JSON-serialisable objects so it can be
    passed directly to ``json.dumps``, a REST API, or a templating engine.
    """

    #: Internal/metric fields that should never appear in the report.
    _EXCLUDED_FIELDS: List[str] = [
        "path_id",
        "curvature_profile",
        "curvature_points",
        "bending_angles",
        "max_curvature_point",
        "spatial_relationships",
    ]

    #: Assumed (non-calibrated) pixel-to-millimetre scale factor used for the
    #: demo. NOT DICOM-calibrated.
    PIXEL_SPACING_MM = 0.1

    #: Text explaining that physical (mm) measurements are estimates only.
    SCALE_DISCLAIMER_TEXT = (
        "Physical measurements are estimated using an assumed "
        "0.1 mm/pixel scale and are not DICOM-calibrated. "
        "For research/demo purposes only."
    )

    #: Mapping from raw metric key to its human-friendly display name.
    _METRIC_NAMES: Dict[str, str] = {
        "length_mm": "Estimated Canal Length (mm)",
        "length_pixels": "Canal Length (Pixels)",
        "entry_angle_deg": "Entry Angle",
        "exit_angle_deg": "Exit Angle",
        "max_deviation_angle": "Maximum Deviation Angle",
        "principal_direction": "Principal Direction",
        "confidence_score": "Path Confidence (Heuristic)",
    }

    def build(self, result: PipelineResult) -> Dict[str, Any]:
        """Build the complete report dictionary from a pipeline result.

        Parameters
        ----------
        result : PipelineResult
            The result object produced by the analysis pipeline.

        Returns
        -------
        Dict[str, Any]
            A JSON-serialisable dictionary describing the clinical outcome.

        Notes
        -----
        The returned dictionary follows this structure::

            {
                "generated_at": "<iso timestamp>",
                "pipeline_status": {"success": bool, "message": str},
                "detection_summary": {name: count},
                "measurement": {
                    "available": bool,
                    "reason": str,
                    "distance_pixels": float | None,
                },
                "morphology": [ {metric: value}, ... ],
                "clinical_summary": {
                    "canal_detected": bool,
                    "morphology_completed": bool,
                    "distance_available": bool,
                    "recommendation": str,
                }
            }
"""
        return {
            "generated_at": self._timestamp(),
            "pipeline_status": self._pipeline_status(result),
            "detection_summary": self._detection_summary(result),
            "measurement": self._measurement(result),
            "morphology": self._morphology(result),
            "clinical_summary": self._clinical_summary(result),
            "scale": self._scale_metadata(),
        }

    def _scale_metadata(self) -> Dict[str, Any]:
        """Return structured metadata describing the pixel-to-mm scale.

        The physical (mm) measurements rely on an assumed, non-calibrated
        scale factor. This metadata makes that assumption explicit so
        downstream consumers (JSON, CSV, PDF) can present it transparently.

        Returns
        -------
        Dict[str, Any]
            A dictionary with the assumed scale factor, its calibration
            status and the human-readable disclaimer text.
        """
        return {
            "pixel_to_mm_scale": self.PIXEL_SPACING_MM,
            "calibrated": False,
            "disclaimer": self.SCALE_DISCLAIMER_TEXT,
        }

    # ------------------------------------------------------------------
    # Individual section builders
    # ------------------------------------------------------------------
    def _timestamp(self) -> str:
        """Return the current UTC-aware ISO timestamp.

        Returns
        -------
        str
            The current date/time in ISO 8601 format.
        """
        return datetime.now().isoformat()

    def _pipeline_status(self, result: PipelineResult) -> Dict[str, Any]:
        """Build the ``pipeline_status`` report section.

        Parameters
        ----------
        result : PipelineResult
            The pipeline result object.

        Returns
        -------
        Dict[str, Any]
            A dictionary containing ``success`` and ``message``.
        """
        return {
            "success": bool(result.success),
            "message": str(result.message),
        }

    def _detection_summary(self, result: PipelineResult) -> Dict[str, Any]:
        """Build the ``detection_summary`` report section.

        Parameters
        ----------
        result : PipelineResult
            The pipeline result object.

        Returns
        -------
        Dict[str, Any]
            A mapping of detected object names to their counts.
        """
        summary: Dict[str, Any] = {}
        raw_summary = getattr(result, "detection_summary", None) or {}
        for name, count in raw_summary.items():
            summary[str(name)] = int(count)
        return summary

    def _measurement(self, result: PipelineResult) -> Dict[str, Any]:
        """Build the ``measurement`` report section.

        Parameters
        ----------
        result : PipelineResult
            The pipeline result object.

        Returns
        -------
        Dict[str, Any]
            A dictionary containing the availability flag, the reason when
            measurement was skipped, the primary tooth-to-canal distance and
            the secondary tooth-to-centerline distance in pixels (each rounded
            to two decimal places, or ``None`` if unavailable).
        """
        available = bool(getattr(result, "measurement_available", False))
        reason = str(getattr(result, "measurement_reason", "") or "")

        distance_pixels: Any = None
        tooth_centerline_distance_pixels: Any = None
        if available:
            distance = getattr(result, "distance", None) or {}
            if isinstance(distance, dict):
                raw_distance = distance.get("distance_pixels")
                distance_pixels = self._round(raw_distance)

                raw_secondary = distance.get("tooth_centerline_distance_pixels")
                tooth_centerline_distance_pixels = self._round(raw_secondary)

        return {
            "available": available,
            "reason": reason,
            "distance_pixels": distance_pixels,
            "tooth_centerline_distance_pixels": tooth_centerline_distance_pixels,
        }

    def _morphology(self, result: PipelineResult) -> List[Dict[str, Any]]:
        """Build the ``morphology`` report section.

        Parameters
        ----------
        result : PipelineResult
            The pipeline result object.

        Returns
        -------
        List[Dict[str, Any]]
            A list of dictionaries, one per nerve path, where each dictionary
            contains the friendly, human-readable clinical metrics.

        Notes
        -----
        Internal fields are removed, floats are rounded to two decimal
        places, and ``confidence_score`` is converted to a percentage value.
        """
        morphology = getattr(result, "morphology", None) or []
        entries: List[Dict[str, Any]] = []

        for path in morphology:
            entries.append(self._path_metrics(path))

        return entries

    def _path_metrics(self, path: Any) -> Dict[str, Any]:
        """Convert a single nerve-path metrics object into a report dict.

        Parameters
        ----------
        path : Any
            A ``NervePathMetrics`` (or equivalent) object exposing its
            attributes.

        Returns
        -------
        Dict[str, Any]
            A dictionary of friendly metric names to formatted values.
        """
        metrics: Dict[str, Any] = {}

        for key, value in self._iter_attributes(path):
            if key in self._EXCLUDED_FIELDS:
                continue
            metrics[self._METRIC_NAMES.get(key, key)] = self._format_value(key, value)

        return metrics

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _clinical_summary(self, result: PipelineResult) -> Dict[str, Any]:
        """Build the ``clinical_summary`` report section.

        Parameters
        ----------
        result : PipelineResult
            The pipeline result object.

        Returns
        -------
        Dict[str, Any]
            A dictionary summarising the clinical outcome and providing a
            recommendation based on whether the distance measurement was
            available.
        """
        canal_detected = bool(getattr(result, "success", False))
        morphology_completed = bool(getattr(result, "morphology", None))
        distance_available = bool(getattr(result, "measurement_available", False))

        if distance_available:
            recommendation = "Proceed with clinical review."
        else:
            recommendation = (
                "Review tooth segmentation or use an image with a clearly "
                "visible tooth structure for distance analysis."
            )

        return {
            "canal_detected": canal_detected,
            "morphology_completed": morphology_completed,
            "distance_available": distance_available,
            "recommendation": recommendation,
        }

    def _iter_attributes(self, obj: Any) -> List[tuple]:
        """Return the object's attributes as a list of ``(key, value)`` pairs.

        Parameters
        ----------
        obj : Any
            The object whose attributes should be enumerated.

        Returns
        -------
        List[tuple]
            A list of ``(key, value)`` tuples. Falls back to the dataclass
            ``__dict__`` when available.
        """
        attributes = getattr(obj, "__dict__", None)
        if isinstance(attributes, dict):
            return list(attributes.items())
        return []

    def _format_value(self, key: str, value: Any) -> Any:
        """Format a single metric value for the report.

        Parameters
        ----------
        key : str
            The raw metric key (used to detect ``confidence_score``).
        value : Any
            The raw metric value.

        Returns
        -------
        Any
            The formatted value: a percentage integer for
            ``confidence_score``, a two-decimal float for other numbers,
            or the value unchanged otherwise.
        """
        if key == "confidence_score" and isinstance(value, Number):
            return int(round(float(value) * 100))
        if isinstance(value, Number):
            return self._round(value)
        return value

    def _round(self, value: Any) -> Any:
        """Round a numeric value to two decimal places.

        Parameters
        ----------
        value : Any
            The value to round. Non-numeric values are returned unchanged.

        Returns
        -------
        Any
            The value rounded to two decimal places if it is numeric,
            otherwise the original value.
        """
        if value is None:
            return None
        if isinstance(value, Number):
            return round(float(value), 2)
        return value
