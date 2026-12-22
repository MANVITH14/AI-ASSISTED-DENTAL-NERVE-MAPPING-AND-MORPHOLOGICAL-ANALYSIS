"""
AnalysisResult database model.
"""

import json
from typing import Any, Dict, List, Optional
from uuid import uuid4

from webapp import db


class AnalysisResult(db.Model):
    """Clinical analysis metrics, structured JSON findings, and artifact paths.

    Stored per analysis record. No binary image payloads are stored in the
    database; only metadata and secure relative file paths.
    """

    __tablename__ = "analysis_results"

    id = db.Column(
        db.String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    analysis_id = db.Column(
        db.String(36),
        db.ForeignKey("analyses.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )

    # Core Detection & Measurement Flags
    canal_detected = db.Column(
        db.Boolean,
        default=False,
        nullable=False,
    )
    tooth_detected = db.Column(
        db.Boolean,
        default=False,
        nullable=False,
    )
    measurement_available = db.Column(
        db.Boolean,
        default=False,
        nullable=False,
    )

    # Quantitative Measurements (in pixels; physical calibration estimated in scale metadata)
    distance_pixels = db.Column(
        db.Float,
        nullable=True,
    )
    tooth_centerline_distance_pixels = db.Column(
        db.Float,
        nullable=True,
    )

    # Serialized Structured Findings
    morphology_json = db.Column(
        db.Text,
        nullable=True,
    )
    detection_summary_json = db.Column(
        db.Text,
        nullable=True,
    )
    clinical_summary_json = db.Column(
        db.Text,
        nullable=True,
    )

    # Relative Paths to Generated Visualizations and Masks
    overlay_path = db.Column(
        db.String(500),
        nullable=True,
    )
    canal_mask_path = db.Column(
        db.String(500),
        nullable=True,
    )
    tooth_mask_path = db.Column(
        db.String(500),
        nullable=True,
    )
    centerline_path = db.Column(
        db.String(500),
        nullable=True,
    )
    distance_path = db.Column(
        db.String(500),
        nullable=True,
    )

    # Relative Paths to Exported Reports
    pdf_path = db.Column(
        db.String(500),
        nullable=True,
    )
    json_path = db.Column(
        db.String(500),
        nullable=True,
    )
    csv_path = db.Column(
        db.String(500),
        nullable=True,
    )

    # Relationship back to Analysis
    analysis = db.relationship(
        "Analysis",
        back_populates="result",
    )

    def set_morphology(self, data: List[Dict[str, Any]]) -> None:
        """Serialize morphology metrics list to JSON."""
        self.morphology_json = json.dumps(data) if data is not None else None

    def get_morphology(self) -> Optional[List[Dict[str, Any]]]:
        """Deserialize morphology JSON to Python list."""
        if not self.morphology_json:
            return None
        try:
            return json.loads(self.morphology_json)
        except (ValueError, TypeError):
            return None

    def set_detection_summary(self, data: Dict[str, Any]) -> None:
        """Serialize detection summary dictionary to JSON."""
        self.detection_summary_json = json.dumps(data) if data is not None else None

    def get_detection_summary(self) -> Optional[Dict[str, Any]]:
        """Deserialize detection summary JSON to Python dict."""
        if not self.detection_summary_json:
            return None
        try:
            return json.loads(self.detection_summary_json)
        except (ValueError, TypeError):
            return None

    def set_clinical_summary(self, data: Dict[str, Any]) -> None:
        """Serialize clinical summary dictionary to JSON."""
        self.clinical_summary_json = json.dumps(data) if data is not None else None

    def get_clinical_summary(self) -> Optional[Dict[str, Any]]:
        """Deserialize clinical summary JSON to Python dict."""
        if not self.clinical_summary_json:
            return None
        try:
            return json.loads(self.clinical_summary_json)
        except (ValueError, TypeError):
            return None

    def __repr__(self) -> str:
        return (
            f"<AnalysisResult id={self.id} analysis_id={self.analysis_id} "
            f"canal_detected={self.canal_detected}>"
        )
