"""
Forms for Clinic Owner Doctor Management.
"""

from flask_wtf import FlaskForm
from wtforms import PasswordField, StringField, SubmitField
from wtforms.validators import DataRequired, Email, EqualTo, Length, Optional


class DoctorCreateForm(FlaskForm):
    """Form used by Clinic Owners to provision new Doctor accounts in their clinic."""

    name = StringField(
        "Doctor Full Name",
        validators=[
            DataRequired(message="Doctor full name is required."),
            Length(min=2, max=100, message="Name must be between 2 and 100 characters."),
        ],
    )
    email = StringField(
        "Doctor Email Address",
        validators=[
            DataRequired(message="Doctor email address is required."),
            Email(message="Please enter a valid email address."),
            Length(max=255, message="Email must be less than 255 characters."),
        ],
    )
    specialty = StringField(
        "Clinical Specialty (Optional)",
        validators=[
            Optional(),
            Length(max=100, message="Specialty must be less than 100 characters."),
        ],
    )
    license_number = StringField(
        "Medical / Dental License Number (Optional)",
        validators=[
            Optional(),
            Length(max=100, message="License number must be less than 100 characters."),
        ],
    )
    password = PasswordField(
        "Temporary Password",
        validators=[
            DataRequired(message="Password is required."),
            Length(min=8, max=128, message="Password must be at least 8 characters long."),
        ],
    )
    password_confirm = PasswordField(
        "Confirm Temporary Password",
        validators=[
            DataRequired(message="Please confirm the password."),
            EqualTo("password", message="Passwords must match."),
        ],
    )
    submit = SubmitField("Create Doctor Account")
