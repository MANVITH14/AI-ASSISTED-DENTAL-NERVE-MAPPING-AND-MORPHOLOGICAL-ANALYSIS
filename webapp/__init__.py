"""
Web application package for the Dental Nerve Mapping system.

Provides the Flask Application Factory (create_app), database, authentication,
CSRF protection, rate limiting extensions, and migration support.
"""

import os
from flask import Flask
from flask_login import LoginManager
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from webapp.config import config

db = SQLAlchemy()
login_manager = LoginManager()
csrf = CSRFProtect()
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[],
)

# Optional Flask-Migrate integration for Alembic migrations
try:
    from flask_migrate import Migrate
    migrate = Migrate()
except ImportError:
    migrate = None

# Configure LoginManager
login_manager.login_view = "auth.login"
login_manager.login_message = "Please sign in to access this page."
login_manager.login_message_category = "warning"


@login_manager.user_loader
def load_user(user_id: str):
    """Load user by UUID primary key for session management."""
    from webapp.models.user import User
    return db.session.get(User, user_id)


def create_app(config_name=None):
    """Application factory for creating and configuring the Flask app.

    Parameters
    ----------
    config_name : str, optional
        Configuration mode ('development', 'testing', 'production').
        Defaults to the value of FLASK_CONFIG or FLASK_ENV, or 'default'.

    Returns
    -------
    Flask
        Configured Flask application instance with extensions and blueprints initialized.
    """
    if config_name is None:
        config_name = os.environ.get("FLASK_CONFIG") or os.environ.get("FLASK_ENV", "default")

    app = Flask(__name__)
    app_config = config.get(config_name, config["default"])
    app.config.from_object(app_config)

    # Initialize configuration-level hooks (directories, checks)
    app_config.init_app(app)

    # Initialize extensions
    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)

    # Initialize limiter with graceful fallback if optional backend drivers are missing
    try:
        limiter.init_app(app)
    except Exception as exc:
        import warnings
        warnings.warn(
            f"Configured rate limiter storage failed to initialize ({exc}); falling back to in-memory limiter.",
            RuntimeWarning,
        )
        app.config["RATELIMIT_STORAGE_URI"] = "memory://"
        limiter.init_app(app)

    # Bind migration tooling if Flask-Migrate is available
    if migrate is not None:
        migrate.init_app(app, db)

    # Register blueprints
    from webapp.auth.routes import auth_bp
    app.register_blueprint(auth_bp, url_prefix="/auth")

    from webapp.analysis.routes import analysis_bp
    app.register_blueprint(analysis_bp, url_prefix="/analysis")

    from webapp.clinic.routes import clinic_bp
    app.register_blueprint(clinic_bp)

    from webapp.health.routes import health_bp
    app.register_blueprint(health_bp, url_prefix="/health")

    from webapp.main.routes import main_bp
    app.register_blueprint(main_bp)

    # Auto-create tables for local prototype development if using SQLite
    if app.config.get("TESTING") or "sqlite" in app.config.get("SQLALCHEMY_DATABASE_URI", ""):
        with app.app_context():
            import webapp.models  # noqa: F401
            try:
                db.create_all()
                from webapp.models.clinic import Clinic
                from webapp.models.user import DEFAULT_CLINIC_ID
                if not db.session.get(Clinic, DEFAULT_CLINIC_ID):
                    default_clinic = Clinic(
                        id=DEFAULT_CLINIC_ID,
                        name="Legacy Clinic",
                        email="admin@legacyclinic.org",
                        is_active=True,
                    )
                    db.session.add(default_clinic)
                    db.session.commit()
            except Exception:
                db.session.rollback()

    return app
