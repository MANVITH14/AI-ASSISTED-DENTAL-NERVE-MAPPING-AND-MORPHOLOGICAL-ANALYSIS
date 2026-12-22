"""
Main application blueprint for dashboard and user profile views.
"""

from flask import Blueprint

main_bp = Blueprint("main", __name__)

from webapp.main import routes  # noqa: E402, F401
