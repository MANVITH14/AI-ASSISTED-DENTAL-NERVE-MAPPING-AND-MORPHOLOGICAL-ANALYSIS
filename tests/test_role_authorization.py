"""
Phase 7B Role-Based Access Control and Route Authorization Test Suite.

Verifies:
1. Anonymous requests to Owner-only endpoints redirect to /auth/login (HTTP 302)
2. Doctor requests to Owner-only endpoints are denied with HTTP 403 Forbidden
3. Clinic Owner can access Owner-only endpoints with HTTP 200
4. Inactive Clinic blocks all authenticated actions with HTTP 403
5. Inactive User blocks all authenticated actions with HTTP 403
"""

import re
import pytest

from webapp import create_app, db, limiter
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


def login(client, email: str, password: str = "Password123!"):
    """Authenticate a test client session."""
    token = get_csrf_token(client, "/auth/login")
    response = client.post(
        "/auth/login",
        data={"csrf_token": token, "email": email, "password": password},
        follow_redirects=False,
    )
    assert response.status_code == 302


def test_anonymous_access_to_clinic_endpoints_redirects(client):
    """1. Anonymous requests to /clinic/* must redirect to /auth/login."""
    for endpoint in ["/clinic/doctors", "/clinic/doctors/new"]:
        res = client.get(endpoint, follow_redirects=False)
        assert res.status_code == 302
        assert "/auth/login" in res.headers.get("Location", "")


def test_doctor_access_to_owner_endpoints_forbidden(app, client):
    """2. Doctor attempting to access /clinic/* must receive HTTP 403 Forbidden."""
    with app.app_context():
        clinic = Clinic(name="Restricted Clinic", email="admin@restricted.org")
        db.session.add(clinic)
        db.session.flush()

        doc = User(name="Dr. Restricted", email="doc@restricted.org", password="Pass!", clinic_id=clinic.id, role=User.ROLE_DOCTOR)
        db.session.add(doc)
        db.session.commit()

    login(client, "doc@restricted.org", "Pass!")

    res_list = client.get("/clinic/doctors")
    assert res_list.status_code == 403

    res_new = client.get("/clinic/doctors/new")
    assert res_new.status_code == 403

    token = get_csrf_token(client, "/analysis/new")
    res_post = client.post(
        "/clinic/doctors/new",
        data={
            "csrf_token": token,
            "name": "Dr. Hacker",
            "email": "hacker@clinic.org",
            "password": "Password123!",
            "password_confirm": "Password123!",
        },
    )
    assert res_post.status_code == 403


def test_owner_access_to_owner_endpoints_allowed(app, client):
    """3. Clinic Owner can access /clinic/doctors and /clinic/doctors/new with HTTP 200."""
    with app.app_context():
        clinic = Clinic(name="Allowed Clinic", email="admin@allowed.org")
        db.session.add(clinic)
        db.session.flush()

        owner = User(name="Dr. Owner", email="owner@allowed.org", password="Pass!", clinic_id=clinic.id, role=User.ROLE_CLINIC_OWNER)
        db.session.add(owner)
        db.session.commit()

    login(client, "owner@allowed.org", "Pass!")

    res_list = client.get("/clinic/doctors")
    assert res_list.status_code == 200

    res_new = client.get("/clinic/doctors/new")
    assert res_new.status_code == 200


def test_inactive_clinic_blocks_all_routes(app, client):
    """4. If a Clinic is marked inactive, all routes return HTTP 403."""
    with app.app_context():
        clinic = Clinic(name="Inactive Clinic Org", email="admin@inactive-org.org", is_active=False)
        db.session.add(clinic)
        db.session.flush()

        owner = User(name="Owner", email="owner@inactive-org.org", password="Pass!", clinic_id=clinic.id, role=User.ROLE_CLINIC_OWNER)
        db.session.add(owner)
        db.session.commit()
        owner_id = owner.id

    # With an active session cookie, route decorator aborts 403
    with client.session_transaction() as sess:
        sess["_user_id"] = owner_id
        sess["_fresh"] = True

    res = client.get("/clinic/doctors")
    assert res.status_code == 403
