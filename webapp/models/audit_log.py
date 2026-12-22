"""
AuditLog database model for tracking security and clinical actions across tenants.
"""

import json
from datetime import datetime
from typing import Any, Dict, Optional
from uuid import uuid4

from webapp import db


class AuditLog(db.Model):
    """Immutable audit trail entry recording who, what, when, and which tenant."""

    __tablename__ = "audit_logs"

    id = db.Column(
        db.String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    clinic_id = db.Column(
        db.String(36),
        db.ForeignKey("clinics.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    user_id = db.Column(
        db.String(36),
        db.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    action = db.Column(
        db.String(50),
        nullable=False,
        index=True,
    )
    resource_type = db.Column(
        db.String(50),
        nullable=True,
    )
    resource_id = db.Column(
        db.String(36),
        nullable=True,
    )
    timestamp = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        nullable=False,
        index=True,
    )
    ip_address = db.Column(
        db.String(50),
        nullable=True,
    )
    metadata_json = db.Column(
        db.Text,
        nullable=True,
    )

    # Composite indexes for high-frequency audit query filters
    __table_args__ = (
        db.Index("idx_audit_clinic_time", "clinic_id", "timestamp"),
        db.Index("idx_audit_user_time", "user_id", "timestamp"),
        db.Index("idx_audit_action_time", "action", "timestamp"),
        db.Index("idx_audit_resource", "resource_type", "resource_id"),
    )

    # Relationships
    clinic = db.relationship(
        "Clinic",
        back_populates="audit_logs",
    )
    user = db.relationship(
        "User",
        back_populates="audit_logs",
    )

    def __init__(
        self,
        action: str,
        clinic_id: str = None,
        user_id: str = None,
        resource_type: str = None,
        resource_id: str = None,
        ip_address: str = None,
        metadata: Dict[str, Any] = None,
        timestamp: datetime = None,
        id: str = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if id:
            self.id = id
        self.action = action
        self.clinic_id = clinic_id
        self.user_id = user_id
        self.resource_type = resource_type
        self.resource_id = str(resource_id) if resource_id else None
        self.ip_address = ip_address
        self.timestamp = timestamp or datetime.utcnow()
        if metadata:
            self.set_metadata(metadata)

    def set_metadata(self, data: Dict[str, Any]) -> None:
        """Safely serialize metadata dictionary to JSON."""
        if data is None:
            self.metadata_json = None
            return
        try:
            self.metadata_json = json.dumps(data)
        except (TypeError, ValueError):
            self.metadata_json = json.dumps({"raw_str": str(data)})

    def get_metadata(self) -> Dict[str, Any]:
        """Deserialize metadata JSON to Python dictionary."""
        if not self.metadata_json:
            return {}
        try:
            return json.loads(self.metadata_json)
        except (TypeError, ValueError):
            return {}

    def __repr__(self) -> str:
        return (
            f"<AuditLog id={self.id} clinic_id={self.clinic_id} "
            f"user_id={self.user_id} action={self.action} time={self.timestamp}>"
        )
