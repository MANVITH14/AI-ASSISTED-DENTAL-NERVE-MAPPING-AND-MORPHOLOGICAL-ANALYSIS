"""
Clinic / Hospital database model.

Represents the primary tenant boundary in the multi-tenant architecture.
"""

from datetime import datetime
from uuid import uuid4

from webapp import db


class Clinic(db.Model):
    """Primary tenant entity representing a dental clinic or hospital organization."""

    __tablename__ = "clinics"

    id = db.Column(
        db.String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    name = db.Column(
        db.String(150),
        nullable=False,
    )
    email = db.Column(
        db.String(255),
        unique=True,
        index=True,
        nullable=False,
    )
    phone = db.Column(
        db.String(50),
        nullable=True,
    )
    address = db.Column(
        db.String(255),
        nullable=True,
    )
    license_number = db.Column(
        db.String(100),
        nullable=True,
    )
    is_active = db.Column(
        db.Boolean,
        default=True,
        nullable=False,
        index=True,
    )
    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        nullable=False,
    )
    updated_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    # Relationships (Non-cascading delete to preserve clinical records)
    users = db.relationship(
        "User",
        back_populates="clinic",
        lazy="dynamic",
    )
    analyses = db.relationship(
        "Analysis",
        back_populates="clinic",
        lazy="dynamic",
    )
    audit_logs = db.relationship(
        "AuditLog",
        back_populates="clinic",
        lazy="dynamic",
    )

    def __init__(
        self,
        name: str,
        email: str,
        phone: str = None,
        address: str = None,
        license_number: str = None,
        is_active: bool = True,
        id: str = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if id:
            self.id = id
        self.name = name.strip() if name else ""
        self.email = email.strip().lower() if email else ""
        self.phone = phone.strip() if phone else None
        self.address = address.strip() if address else None
        self.license_number = license_number.strip() if license_number else None
        self.is_active = bool(is_active)

    def __repr__(self) -> str:
        return f"<Clinic id={self.id} name={self.name} is_active={self.is_active}>"
