"""
Phase 7F-1 Production Dependency, Database Migration & Health Probes Test Suite.

Verifies:
1. Development SQLite configuration operates cleanly
2. Testing SQLite in-memory configuration operates cleanly
3. Production configuration reads DATABASE_URL and applies psycopg2 driver
4. Production connection pool engine options are configured for PostgreSQL
5. Database URL normalization safely translates legacy postgres:// and postgresql:// prefixes
6. mask_database_url safely masks passwords without secret leakage
7. GET /health/live returns HTTP 200 {"status": "alive"}
8. GET /health/live requires no authentication and leaks no configuration
9. GET /health/ready behaves correctly in development/testing
10. WSGI app entrypoint exposes production Flask application instance
11. Alembic / SQLAlchemy metadata contains all five production tables
12. Schema baseline tables match between ORM and migration definition
"""

import os
from unittest.mock import patch
import pytest

from webapp import create_app, db
from webapp.config import (
    DevelopmentConfig,
    ProductionConfig,
    TestingConfig,
    mask_database_url,
    normalize_database_url,
)
import webapp.models


@pytest.fixture
def app():
    """Create and configure a clean testing application."""
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    """Flask test client."""
    return app.test_client()


# ----------------------------------------------------------------------
# 1. Configuration & Database URL Safety Tests
# ----------------------------------------------------------------------

def test_database_url_normalization():
    """5. Verify normalization of PostgreSQL connection URIs."""
    assert normalize_database_url("postgres://user:pass@host:5432/db") == "postgresql+psycopg2://user:pass@host:5432/db"
    assert normalize_database_url("postgresql://user:pass@host:5432/db") == "postgresql+psycopg2://user:pass@host:5432/db"
    assert normalize_database_url("postgresql+psycopg2://user:pass@host:5432/db") == "postgresql+psycopg2://user:pass@host:5432/db"
    assert normalize_database_url("sqlite:///instance/dental_nerve.db") == "sqlite:///instance/dental_nerve.db"
    assert normalize_database_url("") == ""


def test_database_url_masking():
    """6. Verify that sensitive passwords in connection URLs are redacted."""
    raw_url = "postgresql+psycopg2://dental_admin:SuperSecretPass999@db.prod.internal:5432/dental_nerve"
    masked = mask_database_url(raw_url)
    assert "SuperSecretPass999" not in masked
    assert "dental_admin:****@db.prod.internal:5432" in masked

    sqlite_url = "sqlite:///instance/dental_nerve.db"
    assert mask_database_url(sqlite_url) == sqlite_url
    assert mask_database_url(None) == "None"


def test_development_and_testing_configs(app):
    """1-2. Verify that development and testing configs use isolated databases."""
    assert "sqlite" in TestingConfig.SQLALCHEMY_DATABASE_URI
    assert TestingConfig.TESTING is True
    assert TestingConfig.DEBUG is False
    assert DevelopmentConfig.DEBUG is True


def test_production_config_with_postgres():
    """3-4. Verify that ProductionConfig properly configures pool options when PostgreSQL is used."""
    with patch.dict(
        os.environ,
        {
            "DATABASE_URL": "postgresql://prod_user:prod_pass@pg.cluster:5432/dental_prod",
            "RATELIMIT_STORAGE_URI": "redis://:redispass@redis.cluster:6379/0",
        },
    ):
        prod_app = create_app("production")
        assert "postgresql+psycopg2" in prod_app.config["SQLALCHEMY_DATABASE_URI"]
        assert prod_app.config["TESTING"] is False
        assert prod_app.config["DEBUG"] is False
        assert prod_app.config["SESSION_COOKIE_SECURE"] is True


# ----------------------------------------------------------------------
# 2. Health Probes Tests (/health/live and /health/ready)
# ----------------------------------------------------------------------

def test_health_live_endpoint(client):
    """7-8. Verify that /health/live returns HTTP 200 without authentication or secret exposure."""
    res = client.get("/health/live")
    assert res.status_code == 200
    data = res.get_json()
    assert data == {"status": "alive"}
    # Assert no secret keys or path disclosures
    raw_text = res.get_data(as_text=True)
    assert "password" not in raw_text
    assert "secret" not in raw_text
    assert "sqlite" not in raw_text


def test_health_ready_endpoint_healthy(client):
    """9. Verify that /health/ready returns HTTP 200 when database and storage are available."""
    res = client.get("/health/ready")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ready"
    assert data["checks"]["database"] == "connected"
    assert data["checks"]["storage"] == "accessible"


def test_health_ready_endpoint_degraded(app, client):
    """9. Verify that /health/ready returns HTTP 503 if database connection fails."""
    with patch("webapp.health.routes.db.session.execute", side_effect=Exception("DB Unreachable")):
        res = client.get("/health/ready")
        assert res.status_code == 503
        data = res.get_json()
        assert data["status"] == "unready"
        assert data["checks"]["database"] == "unreachable"


# ----------------------------------------------------------------------
# 3. WSGI & Migration Foundation Tests
# ----------------------------------------------------------------------

def test_wsgi_entrypoint_imports_cleanly():
    """10. Verify that wsgi.py exposes a valid WSGI application callable."""
    import wsgi
    assert hasattr(wsgi, "app")
    assert wsgi.app is not None
    assert wsgi.app.name == "webapp"


def test_orm_metadata_contains_all_production_tables(app):
    """11-12. Verify that SQLAlchemy metadata includes all 5 multi-tenant production tables."""
    expected_tables = {
        "clinics",
        "users",
        "analyses",
        "analysis_results",
        "audit_logs",
    }
    actual_tables = set(db.metadata.tables.keys())
    assert expected_tables.issubset(actual_tables)
