import os
import re
from pathlib import Path
from urllib.parse import urlparse, urlunparse

# Base project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Legacy path constants preserved for backward compatibility with existing webapp/app.py
MODEL_PATH = BASE_DIR / "models" / "best.pt"
UPLOAD_FOLDER = BASE_DIR / "webapp" / "uploads"
OUTPUT_FOLDER = BASE_DIR / "output" / "pipeline"

# Ensure directories exist
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# Allowed file extensions for uploaded radiographs
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def normalize_database_url(url: str) -> str:
    """Normalize legacy or generic database URLs for SQLAlchemy 2.0+ and psycopg2.

    Converts:
        postgres://... -> postgresql+psycopg2://...
        postgresql://... -> postgresql+psycopg2://...
    Leaves sqlite:// URLs intact.
    """
    if not url:
        return url
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg2://", 1)
    if url.startswith("postgresql://") and not url.startswith("postgresql+"):
        return url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


def mask_database_url(url: str) -> str:
    """Safely redact credentials from a database URL before logging or displaying."""
    if not url or not isinstance(url, str):
        return "None"
    try:
        parsed = urlparse(url)
        if parsed.password:
            netloc_clean = re.sub(r":([^:@]+)@", r":****@", parsed.netloc)
            return urlunparse(parsed._replace(netloc=netloc_clean))
        return url
    except Exception:
        return "<sanitized-database-url>"


class Config:
    """Base application configuration."""

    # Security
    SECRET_KEY = os.environ.get(
        "SECRET_KEY",
        "dev-dental-nerve-mapping-insecure-secret-key-change-in-production",
    )

    # Session Security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = False

    # CSRF & Rate Limiting Defaults
    WTF_CSRF_ENABLED = True
    RATELIMIT_STORAGE_URI = os.environ.get("RATELIMIT_STORAGE_URI", "memory://")

    # Database
    INSTANCE_DIR = BASE_DIR / "instance"
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Default SQLite database path in instance folder; PostgreSQL-ready via DATABASE_URL
    SQLALCHEMY_DATABASE_URI = normalize_database_url(
        os.environ.get(
            "DATABASE_URL",
            f"sqlite:///{INSTANCE_DIR / 'dental_nerve.db'}",
        )
    )

    # Core Directories
    MODEL_PATH = MODEL_PATH
    UPLOAD_FOLDER = UPLOAD_FOLDER
    OUTPUT_FOLDER = OUTPUT_FOLDER
    ANALYSES_FOLDER = BASE_DIR / "output" / "analyses"

    # Upload constraints (16 MB ceiling)
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

    @classmethod
    def init_app(cls, app):
        """Hook for configuration-specific initialization."""
        cls.INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
        cls.ANALYSES_FOLDER.mkdir(parents=True, exist_ok=True)
        # Reassemble production weights if cloned from chunked GitHub parts
        if not cls.MODEL_PATH.exists():
            parts_dir = cls.MODEL_PATH.parent / "parts"
            parts = sorted(parts_dir.glob("best.pt.part*"))
            if parts:
                cls.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                with cls.MODEL_PATH.open("wb") as out_f:
                    for part in parts:
                        out_f.write(part.read_bytes())


class DevelopmentConfig(Config):
    """Development environment configuration."""

    DEBUG = True
    RATELIMIT_STORAGE_URI = os.environ.get("RATELIMIT_STORAGE_URI", "memory://")


class TestingConfig(Config):
    """Testing environment configuration using an in-memory SQLite database."""

    TESTING = True
    DEBUG = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    WTF_CSRF_ENABLED = True
    SESSION_COOKIE_SECURE = False
    RATELIMIT_STORAGE_URI = "memory://"


class ProductionConfig(Config):
    """Production environment configuration."""

    DEBUG = False
    TESTING = False
    SESSION_COOKIE_SECURE = True

    # Normalize production DATABASE_URL
    SQLALCHEMY_DATABASE_URI = normalize_database_url(
        os.environ.get(
            "DATABASE_URL",
            f"sqlite:///{Config.INSTANCE_DIR / 'dental_nerve.db'}",
        )
    )

    # PostgreSQL Production Engine Pool Options (Phase 7F-1)
    # Apply connection pooling when running against PostgreSQL
    if "postgresql" in os.environ.get("DATABASE_URL", ""):
        SQLALCHEMY_ENGINE_OPTIONS = {
            "pool_size": 10,
            "max_overflow": 20,
            "pool_timeout": 30,
            "pool_recycle": 1800,
            "pool_pre_ping": True,
        }
    else:
        SQLALCHEMY_ENGINE_OPTIONS = {}

    # Shared Redis limiter URI for multi-worker scaling (SEC-02)
    RATELIMIT_STORAGE_URI = os.environ.get(
        "RATELIMIT_STORAGE_URI",
        os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
    )

    @classmethod
    def init_app(cls, app):
        super().init_app(app)
        # Dynamically bind DATABASE_URL from environment if configured
        db_url = os.environ.get("DATABASE_URL")
        if db_url:
            app.config["SQLALCHEMY_DATABASE_URI"] = normalize_database_url(db_url)
            if "postgresql" in db_url:
                app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
                    "pool_size": 10,
                    "max_overflow": 20,
                    "pool_timeout": 30,
                    "pool_recycle": 1800,
                    "pool_pre_ping": True,
                }

        # Ensure SECRET_KEY is securely configured in production
        secret = os.environ.get("SECRET_KEY")
        if not secret or secret.startswith("dev-"):
            import warnings
            warnings.warn(
                "Production SECRET_KEY environment variable is missing or insecure.",
                RuntimeWarning,
            )


config = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig,
}
