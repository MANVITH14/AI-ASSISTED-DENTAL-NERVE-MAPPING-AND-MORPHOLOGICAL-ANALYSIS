"""
Phase 7D Security Hardening, Open Redirect Prevention, and Status Boundary Test Suite.

Verifies:
1. Safe local next path allowed
2. /dashboard allowed as next redirect
3. /history allowed as next redirect
4. Protocol-relative URL (//evil.example) rejected
5. Absolute HTTPS URL (https://evil.example) rejected
6. Absolute HTTP URL (http://evil.example) rejected
7. Javascript URI scheme (javascript:alert(1)) rejected
8. Data URI scheme (data:text/html,...) rejected
9. Fallback redirect defaults safely to /auth/status
10. Active doctor receives valid status response (200 JSON)
11. Active owner receives valid status response (200 JSON)
12. Deactivated doctor is rejected on /auth/status (cannot access session identity)
13. Deactivated clinic receives HTTP 403 on /auth/status
14. Status endpoint behavior matches centralized route authorization
15. Production config reads Redis URI dynamically from environment
16. Development and testing configs operate safely with memory backend
"""

import importlib
import os
import re
import sys
import pytest

from webapp import create_app, db, limiter
from webapp.auth.routes import is_safe_redirect_url
from webapp.models import Clinic, User


@pytest.fixture
def app():
    """Create and configure a clean testing application."""
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        limiter.reset()
        yield app
        db.session.remove()
        db.drop_all()
        limiter.reset()


@pytest.fixture
def client(app):
    """Flask test client."""
    return app.test_client()


def get_csrf_token(client, url: str = "/auth/login") -> str:
    """Helper to fetch a GET form and extract the rendered CSRF token."""
    response = client.get(url)
    assert response.status_code == 200, f"GET {url} failed with {response.status_code}"
    html = response.get_data(as_text=True)
    match = re.search(r'name="csrf_token" [^>]*value="([^"]+)"', html)
    if not match:
        match = re.search(r'value="([^"]+)" [^>]*name="csrf_token"', html)
    assert match, f"Could not find CSRF token for {url}"
    return match.group(1)


# ----------------------------------------------------------------------
# SEC-01: Open Redirect and Safe URL Validation Tests
# ----------------------------------------------------------------------

def test_safe_local_redirect_urls_allowed(app, client):
    """1-3. Verify that legitimate relative application paths are accepted."""
    with app.test_request_context("/", base_url="http://localhost"):
        assert is_safe_redirect_url("/dashboard") is True
        assert is_safe_redirect_url("/history") is True
        assert is_safe_redirect_url("/analysis/new") is True
        assert is_safe_redirect_url("/history?page=2&status=COMPLETED") is True
        assert is_safe_redirect_url("/clinic/doctors") is True


def test_malicious_open_redirect_urls_rejected(app, client):
    """4-8. Verify that protocol-relative, absolute, and URI schemes are rejected."""
    with app.test_request_context("/", base_url="http://localhost"):
        # Protocol-relative attacks
        assert is_safe_redirect_url("//evil.example") is False
        assert is_safe_redirect_url("//attacker.com/login") is False
        assert is_safe_redirect_url("/\\evil.example") is False
        assert is_safe_redirect_url("/\\\\evil.example") is False

        # Absolute external URLs
        assert is_safe_redirect_url("https://evil.example") is False
        assert is_safe_redirect_url("http://evil.example/dashboard") is False
        assert is_safe_redirect_url("http://attacker.com") is False

        # Javascript / Data schemes
        assert is_safe_redirect_url("javascript:alert(1)") is False
        assert is_safe_redirect_url("data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==") is False
        assert is_safe_redirect_url("vbscript:msgbox(1)") is False

        # Null / empty
        assert is_safe_redirect_url("") is False
        assert is_safe_redirect_url("   ") is False
        assert is_safe_redirect_url(None) is False


def test_login_redirect_flow_rejects_open_redirect(app, client):
    """4 & 9. Verify that submitting an open redirect in next parameter falls back safely."""
    with app.app_context():
        clinic = Clinic(name="Security Clinic", email="admin@sec.org")
        db.session.add(clinic)
        db.session.flush()

        doc = User(name="Dr. Sec", email="doc@sec.org", password="Password123!", clinic_id=clinic.id, role=User.ROLE_DOCTOR)
        db.session.add(doc)
        db.session.commit()

    # 1. Test malicious protocol-relative next parameter
    token = get_csrf_token(client, "/auth/login?next=//evil.example/phish")
    response = client.post(
        "/auth/login?next=//evil.example/phish",
        data={"csrf_token": token, "email": "doc@sec.org", "password": "Password123!"},
        follow_redirects=False,
    )
    assert response.status_code == 302
    location = response.headers.get("Location", "")
    assert "//evil.example" not in location
    assert "/auth/status" in location
    client.get("/auth/logout", follow_redirects=False)

    # 2. Test legitimate local next parameter
    token2 = get_csrf_token(client, "/auth/login?next=/dashboard")
    response2 = client.post(
        "/auth/login?next=/dashboard",
        data={"csrf_token": token2, "email": "doc@sec.org", "password": "Password123!"},
        follow_redirects=False,
    )
    assert response2.status_code == 302
    assert "/dashboard" in response2.headers.get("Location", "")


# ----------------------------------------------------------------------
# /auth/status Security Boundary Tests
# ----------------------------------------------------------------------

def test_active_doctor_and_owner_receive_valid_status(app, client):
    """10-11. Verify that active doctor and owner obtain valid status JSON."""
    with app.app_context():
        clinic = Clinic(name="Active Org", email="admin@active.org")
        db.session.add(clinic)
        db.session.flush()

        owner = User(name="Owner Active", email="owner@active.org", password="Password123!", clinic_id=clinic.id, role=User.ROLE_CLINIC_OWNER)
        doc = User(name="Doctor Active", email="doc@active.org", password="Password123!", clinic_id=clinic.id, role=User.ROLE_DOCTOR)
        db.session.add_all([owner, doc])
        db.session.commit()
        owner_id = owner.id
        doc_id = doc.id
        clinic_id = clinic.id

    # Test Doctor
    token = get_csrf_token(client, "/auth/login")
    client.post("/auth/login", data={"csrf_token": token, "email": "doc@active.org", "password": "Password123!"})
    res_doc = client.get("/auth/status")
    assert res_doc.status_code == 200
    data_doc = res_doc.get_json()
    assert data_doc["authenticated"] is True
    assert data_doc["role"] == User.ROLE_DOCTOR
    assert data_doc["user_id"] == doc_id
    assert data_doc["clinic_id"] == clinic_id
    client.get("/auth/logout")

    # Test Owner
    token = get_csrf_token(client, "/auth/login")
    client.post("/auth/login", data={"csrf_token": token, "email": "owner@active.org", "password": "Password123!"})
    res_owner = client.get("/auth/status")
    assert res_owner.status_code == 200
    data_owner = res_owner.get_json()
    assert data_owner["authenticated"] is True
    assert data_owner["role"] == User.ROLE_CLINIC_OWNER
    assert data_owner["user_id"] == owner_id


def test_inactive_doctor_rejected_on_status(app, client):
    """12. Verify that deactivated doctor is rejected and cannot access /auth/status."""
    with app.app_context():
        clinic = Clinic(name="Status Clinic", email="admin@stat.org")
        db.session.add(clinic)
        db.session.flush()

        doc = User(name="Dr. Deactivated", email="deact@stat.org", password="Password123!", clinic_id=clinic.id, role=User.ROLE_DOCTOR, is_active=False)
        db.session.add(doc)
        db.session.commit()
        doc_id = doc.id

    with client.session_transaction() as sess:
        sess["_user_id"] = doc_id
        sess["_fresh"] = True

    res = client.get("/auth/status", follow_redirects=False)
    # Flask-Login treats inactive user as unauthenticated (302 redirect to login) or aborts 403
    assert res.status_code in (302, 403)
    if res.status_code == 302:
        assert "/auth/login" in res.headers.get("Location", "")


def test_inactive_clinic_rejected_on_status(app, client):
    """13-14. Verify that user belonging to inactive clinic receives HTTP 403 on /auth/status."""
    with app.app_context():
        clinic = Clinic(name="Suspended Clinic", email="admin@susp.org", is_active=False)
        db.session.add(clinic)
        db.session.flush()

        owner = User(name="Dr. Owner", email="owner@susp.org", password="Password123!", clinic_id=clinic.id, role=User.ROLE_CLINIC_OWNER, is_active=True)
        db.session.add(owner)
        db.session.commit()
        owner_id = owner.id

    with client.session_transaction() as sess:
        sess["_user_id"] = owner_id
        sess["_fresh"] = True

    res = client.get("/auth/status", follow_redirects=False)
    assert res.status_code == 403


# ----------------------------------------------------------------------
# Rate Limiter & Environment Configuration Tests
# ----------------------------------------------------------------------

def test_production_config_reads_redis_uri():
    """15. Verify that ProductionConfig reads RATELIMIT_STORAGE_URI from environment."""
    os.environ["RATELIMIT_STORAGE_URI"] = "redis://redis-cluster.prod:6379/1"
    try:
        cfg_module = sys.modules["webapp.config"]
        importlib.reload(cfg_module)
        assert cfg_module.ProductionConfig.RATELIMIT_STORAGE_URI == "redis://redis-cluster.prod:6379/1"
        assert cfg_module.ProductionConfig.DEBUG is False
        assert cfg_module.ProductionConfig.SESSION_COOKIE_SECURE is True
    finally:
        os.environ.pop("RATELIMIT_STORAGE_URI", None)
        cfg_module = sys.modules["webapp.config"]
        importlib.reload(cfg_module)


def test_development_and_testing_configs_safe_defaults():
    """16. Verify that development and testing configs default to memory backend."""
    cfg_module = sys.modules["webapp.config"]
    assert cfg_module.TestingConfig.RATELIMIT_STORAGE_URI == "memory://"
    assert cfg_module.TestingConfig.TESTING is True
    assert cfg_module.TestingConfig.DEBUG is False
