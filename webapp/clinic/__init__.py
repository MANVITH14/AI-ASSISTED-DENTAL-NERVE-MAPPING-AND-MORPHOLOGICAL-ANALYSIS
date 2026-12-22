"""
Clinic and Doctor Management package for Clinic Owners.
"""

from flask import Blueprint

clinic_bp = Blueprint("clinic", __name__, url_prefix="/clinic")

from webapp.clinic import routes  # noqa: F401, E402
