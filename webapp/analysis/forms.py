"""
Forms for Dental X-ray Upload and Analysis.
"""

from flask_wtf import FlaskForm
from flask_wtf.file import FileAllowed, FileField, FileRequired
from wtforms import SubmitField


class AnalysisUploadForm(FlaskForm):
    """Secure upload form for dental panoramic radiographs."""

    image = FileField(
        "Panoramic Dental Radiograph",
        validators=[
            FileRequired(message="Please select a dental X-ray image to analyze."),
            FileAllowed(
                ["jpg", "jpeg", "png"],
                message="Only .jpg, .jpeg, and .png image formats are supported.",
            ),
        ],
    )
    submit = SubmitField("Run AI Nerve Mapping")
