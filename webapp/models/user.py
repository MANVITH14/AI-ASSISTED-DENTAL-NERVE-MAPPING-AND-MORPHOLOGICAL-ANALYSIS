"""
User database model with Multi-Tenant Clinic scoping and Role-Based Access Control.
"""

from datetime import datetime
from uuid import uuid4
from werkzeug.security import generate_password_hash, check_password_hash

from webapp import db

try:
    from flask_login import UserMixin
except ImportError:
    class UserMixin:
        """Fallback mixin implementing Flask-Login user properties."""

        @property
        def is_authenticated(self):
            return True

        @property
        def is_active(self):
            return getattr(self, "_is_active", True)

        @property
        def is_anonymous(self):
            return False

        def get_id(self):
            return str(self.id)


DEFAULT_CLINIC_ID = "c0000000-0000-0000-0000-000000000001"


class User(UserMixin, db.Model):
    """Registered practitioner or clinic owner user."""

    __tablename__ = "users"

    ROLE_CLINIC_OWNER = "CLINIC_OWNER"
    ROLE_DOCTOR = "DOCTOR"
    VALID_ROLES = {ROLE_CLINIC_OWNER, ROLE_DOCTOR}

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
    role = db.Column(
        db.String(20),
        default=ROLE_DOCTOR,
        nullable=False,
        index=True,
    )
    name = db.Column(
        db.String(100),
        nullable=False,
    )
    email = db.Column(
        db.String(255),
        unique=True,
        index=True,
        nullable=False,
    )
    password_hash = db.Column(
        db.String(255),
        nullable=False,
    )
    specialty = db.Column(
        db.String(100),
        nullable=True,
    )
    license_number = db.Column(
        db.String(100),
        nullable=True,
    )
    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        nullable=False,
    )
    last_login_at = db.Column(
        db.DateTime,
        nullable=True,
    )
    is_active = db.Column(
        db.Boolean,
        default=True,
        nullable=False,
    )

    # Relationships
    clinic = db.relationship(
        "Clinic",
        back_populates="users",
    )
    # Clinical analysis records are preserved if a doctor is deactivated (no cascading deletion)
    analyses = db.relationship(
        "Analysis",
        back_populates="user",
        lazy="dynamic",
    )
    audit_logs = db.relationship(
        "AuditLog",
        back_populates="user",
        lazy="dynamic",
    )

    def __init__(
        self,
        name: str,
        email: str,
        password: str = None,
        clinic_id: str = None,
        role: str = ROLE_DOCTOR,
        specialty: str = None,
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
        self.clinic_id = clinic_id or DEFAULT_CLINIC_ID
        
        # Validate role
        if role not in self.VALID_ROLES:
            raise ValueError(
                f"Invalid user role '{role}'. Must be one of {sorted(self.VALID_ROLES)}."
            )
        self.role = role
        
        self.specialty = specialty.strip() if specialty else None
        self.license_number = license_number.strip() if license_number else None
        self.is_active = bool(is_active)

        if password:
            self.set_password(password)

    @property
    def is_clinic_owner(self) -> bool:
        """Check if user has clinic owner privileges."""
        return self.role == self.ROLE_CLINIC_OWNER

    @property
    def is_doctor(self) -> bool:
        """Check if user has doctor role."""
        return self.role == self.ROLE_DOCTOR

    def set_password(self, password: str) -> None:
        """Hash and store the password using PBKDF2-SHA256.

        Plaintext passwords are never stored.
        """
        if not password:
            raise ValueError("Password cannot be empty.")
        self.password_hash = generate_password_hash(
            password,
            method="pbkdf2:sha256",
        )

    def check_password(self, password: str) -> bool:
        """Verify the password against the stored cryptographic hash."""
        if not self.password_hash or not password:
            return False
        return check_password_hash(self.password_hash, password)

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email} role={self.role} clinic_id={self.clinic_id}>"
