"""
Audit Service for recording security and clinical activity events.
"""

import logging
from typing import Any, Dict, Optional
from flask import has_request_context, request
from flask_login import current_user

from webapp import db
from webapp.audit.actions import AuditAction
from webapp.models.audit_log import AuditLog

logger = logging.getLogger("audit")

# Redacted keys that must never appear in audit metadata
REDACTED_KEYS = {
    "password",
    "password_hash",
    "csrf_token",
    "token",
    "secret",
    "cookie",
    "authorization",
    "session",
}


def _sanitize_metadata(metadata: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Recursively scrub sensitive keys and large binary payloads from metadata."""
    if not metadata or not isinstance(metadata, dict):
        return None

    sanitized = {}
    for key, value in metadata.items():
        key_lower = str(key).lower()
        if any(redacted in key_lower for redacted in REDACTED_KEYS):
            sanitized[key] = "[REDACTED]"
        elif isinstance(value, dict):
            sanitized[key] = _sanitize_metadata(value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            sanitized[key] = value
        else:
            sanitized[key] = str(value)[:500]
    return sanitized


def log_event(
    action: str,
    user: Any = None,
    clinic_id: Optional[str] = None,
    resource_type: Optional[str] = None,
    resource_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    ip_address: Optional[str] = None,
) -> Optional[AuditLog]:
    """Create and persist an immutable audit log record.

    Parameters
    ----------
    action : str
        The standardized audit action identifier (from AuditAction).
    user : User, optional
        The user object performing the action. If None, resolves to current_user if authenticated.
    clinic_id : str, optional
        The tenant identifier. Derived server-side from user/current_user if available.
    resource_type : str, optional
        Type of target resource ('analysis', 'user', 'clinic', etc.).
    resource_id : str, optional
        Identifier of the target resource.
    metadata : dict, optional
        Sanitized non-sensitive contextual metadata.
    ip_address : str, optional
        Client IP address. Auto-resolved from request.remote_addr if in request context.

    Returns
    -------
    AuditLog or None
        The saved AuditLog record or None if logging encountered a safe internal failure.
    """
    try:
        # Determine actor and tenant server-side
        actor_id = None
        resolved_clinic_id = clinic_id

        if user is not None and getattr(user, "is_authenticated", True):
            actor_id = getattr(user, "id", None)
            if not resolved_clinic_id and hasattr(user, "clinic_id"):
                resolved_clinic_id = user.clinic_id
        elif has_request_context() and current_user and current_user.is_authenticated:
            actor_id = current_user.id
            if not resolved_clinic_id and hasattr(current_user, "clinic_id"):
                resolved_clinic_id = current_user.clinic_id

        # Determine IP address safely
        resolved_ip = ip_address
        if resolved_ip is None and has_request_context():
            resolved_ip = request.remote_addr

        # Scrub sensitive data from metadata
        clean_metadata = _sanitize_metadata(metadata)

        audit_entry = AuditLog(
            action=action,
            clinic_id=resolved_clinic_id,
            user_id=actor_id,
            resource_type=resource_type,
            resource_id=resource_id,
            ip_address=resolved_ip,
            metadata=clean_metadata,
        )

        db.session.add(audit_entry)
        db.session.commit()
        return audit_entry

    except Exception as exc:
        # Failure Strategy: Log error without crashing primary clinical/authentication operations
        logger.error(
            "Failed to write audit event '%s' for clinic '%s': %s",
            action,
            clinic_id,
            exc,
            exc_info=True,
        )
        try:
            db.session.rollback()
        except Exception:
            pass
        return None
