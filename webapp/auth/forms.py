"""
Authentication forms for User Registration, Clinic Registration, and Login.
"""

from flask_wtf import FlaskForm
from wtforms import BooleanField, PasswordField, StringField, SubmitField
from wtforms.validators import DataRequired, Email, EqualTo, Length, Optional


class SignupForm(FlaskForm):
    """Form for registering a new practitioner or researcher account (legacy/test support)."""

    name = StringField(
        "Full Name",
        validators=[
            DataRequired(message="Full name is required."),
            Length(min=2, max=100, message="Name must be between 2 and 100 characters."),
        ],
    )
    email = StringField(
        "Email Address",
        validators=[
            DataRequired(message="Email address is required."),
            Email(message="Please enter a valid email address."),
            Length(max=255, message="Email must be less than 255 characters."),
        ],
    )
    password = PasswordField(
        "Password",
        validators=[
            DataRequired(message="Password is required."),
            Length(min=8, max=128, message="Password must be at least 8 characters long."),
        ],
    )
    password_confirm = PasswordField(
        "Confirm Password",
        validators=[
            DataRequired(message="Please confirm your password."),
            EqualTo("password", message="Passwords must match."),
        ],
    )
    submit = SubmitField("Register")


class ClinicRegistrationForm(FlaskForm):
    """Form for onboarding a new Hospital / Clinic organization and registering its primary Clinic Owner."""

    # Clinic details
    clinic_name = StringField(
        "Hospital / Clinic Name",
        validators=[
            DataRequired(message="Hospital or Clinic name is required."),
            Length(min=2, max=150, message="Clinic name must be between 2 and 150 characters."),
        ],
    )
    clinic_email = StringField(
        "Clinic Administrative Email",
        validators=[
            DataRequired(message="Clinic administrative email is required."),
            Email(message="Please enter a valid clinic email address."),
            Length(max=255, message="Clinic email must be less than 255 characters."),
        ],
    )
    clinic_phone = StringField(
        "Phone Number",
        validators=[
            Optional(),
            Length(max=50, message="Phone number must be less than 50 characters."),
        ],
    )
    clinic_address = StringField(
        "Facility Address",
        validators=[
            Optional(),
            Length(max=255, message="Address must be less than 255 characters."),
        ],
    )
    clinic_license_number = StringField(
        "Facility License Number",
        validators=[
            Optional(),
            Length(max=100, message="License number must be less than 100 characters."),
        ],
    )

    # Owner details
    owner_name = StringField(
        "Clinic Owner Full Name",
        validators=[
            DataRequired(message="Owner full name is required."),
            Length(min=2, max=100, message="Owner name must be between 2 and 100 characters."),
        ],
    )
    owner_email = StringField(
        "Owner Login Email",
        validators=[
            DataRequired(message="Owner login email is required."),
            Email(message="Please enter a valid owner email address."),
            Length(max=255, message="Owner email must be less than 255 characters."),
        ],
    )
    password = PasswordField(
        "Password",
        validators=[
            DataRequired(message="Password is required."),
            Length(min=8, max=128, message="Password must be at least 8 characters long."),
        ],
    )
    password_confirm = PasswordField(
        "Confirm Password",
        validators=[
            DataRequired(message="Please confirm the password."),
            EqualTo("password", message="Passwords must match."),
        ],
    )
    submit = SubmitField("Register Hospital / Clinic")


class LoginForm(FlaskForm):
    """Form for user authentication and session establishment."""

    email = StringField(
        "Email Address",
        validators=[
            DataRequired(message="Email address is required."),
            Email(message="Please enter a valid email address."),
        ],
    )
    password = PasswordField(
        "Password",
        validators=[
            DataRequired(message="Password is required."),
        ],
    )
    remember_me = BooleanField("Remember Me")
    submit = SubmitField("Sign In")
