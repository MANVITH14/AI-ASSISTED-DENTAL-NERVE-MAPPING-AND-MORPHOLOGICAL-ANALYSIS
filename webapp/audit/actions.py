"""
Central Action Vocabulary and Constants for Audit Logging.
"""


class AuditAction:
    """Standardized action identifiers for security and clinical activity tracking."""

    # Authentication Actions
    AUTH_LOGIN_SUCCESS = "AUTH_LOGIN_SUCCESS"
    AUTH_LOGIN_FAILURE = "AUTH_LOGIN_FAILURE"
    AUTH_LOGOUT = "AUTH_LOGOUT"

    # Clinic & Practitioner Lifecycle Actions
    CLINIC_CREATED = "CLINIC_CREATED"
    DOCTOR_CREATED = "DOCTOR_CREATED"
    DOCTOR_ACTIVATED = "DOCTOR_ACTIVATED"
    DOCTOR_DEACTIVATED = "DOCTOR_DEACTIVATED"

    # Clinical Analysis Lifecycle Actions
    ANALYSIS_CREATED = "ANALYSIS_CREATED"
    ANALYSIS_STARTED = "ANALYSIS_STARTED"
    ANALYSIS_COMPLETED = "ANALYSIS_COMPLETED"
    ANALYSIS_FAILED = "ANALYSIS_FAILED"
    ANALYSIS_VIEWED = "ANALYSIS_VIEWED"

    # Report & Artifact Export Actions
    REPORT_DOWNLOADED = "REPORT_DOWNLOADED"
    ARTIFACT_VIEWED = "ARTIFACT_VIEWED"

    ALL_ACTIONS = {
        AUTH_LOGIN_SUCCESS,
        AUTH_LOGIN_FAILURE,
        AUTH_LOGOUT,
        CLINIC_CREATED,
        DOCTOR_CREATED,
        DOCTOR_ACTIVATED,
        DOCTOR_DEACTIVATED,
        ANALYSIS_CREATED,
        ANALYSIS_STARTED,
        ANALYSIS_COMPLETED,
        ANALYSIS_FAILED,
        ANALYSIS_VIEWED,
        REPORT_DOWNLOADED,
        ARTIFACT_VIEWED,
    }
