"""
Analysis database model with Multi-Tenant Clinic scoping and restrictive deletion policy.
"""

from datetime import datetime
from uuid import uuid4

from webapp import db
from webapp.models.user import DEFAULT_CLINIC_ID


class Analysis(db.Model):
    """An individual dental X-ray analysis job scoped to a clinic tenant and doctor."""

    __tablename__ = "analyses"

    STATUS_QUEUED = "QUEUED"
    STATUS_PROCESSING = "PROCESSING"
    STATUS_COMPLETED = "COMPLETED"
    STATUS_FAILED = "FAILED"
    VALID_STATUSES = {STATUS_QUEUED, STATUS_PROCESSING, STATUS_COMPLETED, STATUS_FAILED}

    id = db.Column(
        db.String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    clinic_id = db.Column(
        db.String(36),
        db.ForeignKey("clinics.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    user_id = db.Column(
        db.String(36),
        db.ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    original_filename = db.Column(
        db.String(255),
        nullable=False,
    )
    stored_filename = db.Column(
        db.String(255),
        nullable=False,
    )
    storage_dir = db.Column(
        db.String(500),
        nullable=False,
    )
    status = db.Column(
        db.String(20),
        default=STATUS_QUEUED,
        nullable=False,
        index=True,
    )
    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        nullable=False,
        index=True,
    )
    completed_at = db.Column(
        db.DateTime,
        nullable=True,
    )
    error_message = db.Column(
        db.Text,
        nullable=True,
    )

    # Relationships
    clinic = db.relationship(
        "Clinic",
        back_populates="analyses",
    )
    user = db.relationship(
        "User",
        back_populates="analyses",
    )
    result = db.relationship(
        "AnalysisResult",
        back_populates="analysis",
        uselist=False,
        cascade="all, delete-orphan",
    )

    def __init__(
        self,
        user_id: str,
        original_filename: str,
        stored_filename: str,
        storage_dir: str,
        clinic_id: str = None,
        status: str = STATUS_QUEUED,
        id: str = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if id:
            self.id = id
        self.user_id = user_id
        self.clinic_id = clinic_id or DEFAULT_CLINIC_ID
        self.original_filename = original_filename
        self.stored_filename = stored_filename
        self.storage_dir = storage_dir
        self.status = status if status in self.VALID_STATUSES else self.STATUS_QUEUED

    def mark_completed(self) -> None:
        """Update status to COMPLETED and set completion timestamp."""
        self.status = self.STATUS_COMPLETED
        self.completed_at = datetime.utcnow()
        self.error_message = None

    def mark_failed(self, error_message: str) -> None:
        """Update status to FAILED and record error message."""
        self.status = self.STATUS_FAILED
        self.completed_at = datetime.utcnow()
        self.error_message = str(error_message)

    def __repr__(self) -> str:
        return (
            f"<Analysis id={self.id} clinic_id={self.clinic_id} "
            f"user_id={self.user_id} status={self.status}>"
        )
