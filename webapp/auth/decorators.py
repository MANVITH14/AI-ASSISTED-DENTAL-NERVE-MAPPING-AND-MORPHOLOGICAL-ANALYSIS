"""
Authorization decorators for Role-Based Access Control and Tenant Isolation.
"""

from functools import wraps
from flask import abort, redirect, url_for
from flask_login import current_user


def role_required(*roles):
    """Enforce that the authenticated user possesses one of the allowed roles.

    Returns:
        302 Redirect to login if unauthenticated.
        403 Forbidden if user is inactive, clinic is inactive, or role is not authorized.
    """
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if not current_user.is_authenticated:
                return redirect(url_for("auth.login"))
            if not current_user.is_active:
                abort(403)
            if not current_user.clinic or not current_user.clinic.is_active:
                abort(403)
            if current_user.role not in roles:
                abort(403)
            return f(*args, **kwargs)
        return decorated_function
    return decorator


def active_clinic_required(f):
    """Enforce that the authenticated user belongs to an active Clinic tenant."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            return redirect(url_for("auth.login"))
        if not current_user.is_active:
            abort(403)
        if not current_user.clinic or not current_user.clinic.is_active:
            abort(403)
        return f(*args, **kwargs)
    return decorated_function
