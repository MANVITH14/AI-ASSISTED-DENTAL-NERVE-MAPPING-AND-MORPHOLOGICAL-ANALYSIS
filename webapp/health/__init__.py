"""
Health Check package for Dental Nerve Mapping system.
"""

from flask import Blueprint

health_bp = Blueprint("health", __name__)

from webapp.health import routes  # noqa: F401, E402

__all__ = ["health_bp"]
