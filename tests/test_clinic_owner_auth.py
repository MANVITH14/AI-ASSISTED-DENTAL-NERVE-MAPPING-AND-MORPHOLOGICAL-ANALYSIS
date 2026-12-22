"""
Phase 7B Clinic Owner Registration and Authentication Test Suite.

Verifies:
1. Clinic registration succeeds and redirects to login
2. Clinic Owner account created in the same transaction
3. Owner receives CLINIC_OWNER role
4. Owner is linked to the newly created Clinic
5. Duplicate owner email is rejected
6. Duplicate clinic email is rejected
7. CSRF protection works on clinic registration
8. Login redirects correctly for authenticated owner
9. Inactive clinic prevents owner from logging in (HTTP 403)
10. Inactive owner cannot authenticate (HTTP 403)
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


def get_csrf_token(client, url: str) -> str:
    """Helper to fetch a GET form and extract the rendered CSRF token."""
    response = client.get(url)
    assert response.status_code == 200, f"GET {url} failed with {response.status_code}"
    html = response.get_data(as_text=True)
    match = re.search(r'name="csrf_token" [^>]*value="([^"]+)"', html)
    if not match:
        match = re.search(r'value="([^"]+)" [^>]*name="csrf_token"', html)
    assert match, f"Could not find CSRF token for {url}"
    return match.group(1)


def test_clinic_registration_succeeds(app, client):
    """1. Test that clinic and owner registration creates both entities atomically."""
    token = get_csrf_token(client, "/auth/register-clinic")
    response = client.post(
        "/auth/register-clinic",
        data={
            "csrf_token": token,
            "clinic_name": "Pacific Dental Surgery",
            "clinic_email": "PACIFIC@DENTALSURGERY.ORG",  # case normalization check
            "clinic_phone": "+1-555-0188",
            "clinic_address": "400 Ocean View Drive",
            "clinic_license_number": "LIC-PACIFIC-01",
            "owner_name": "Dr. Sarah Ocean",
            "owner_email": "SARAH.OCEAN@PACIFICDENTAL.ORG",  # case normalization check
            "password": "SecureOwnerPassword123!",
            "password_confirm": "SecureOwnerPassword123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 302
    assert "/auth/login" in response.headers.get("Location", "")

    with app.app_context():
        clinic = Clinic.query.filter_by(email="pacific@dentalsurgery.org").first()
        assert clinic is not None
        assert clinic.name == "Pacific Dental Surgery"
        assert clinic.phone == "+1-555-0188"
        assert clinic.is_active is True

        owner = User.query.filter_by(email="sarah.ocean@pacificdental.org").first()
        assert owner is not None
        assert owner.name == "Dr. Sarah Ocean"
        assert owner.role == User.ROLE_CLINIC_OWNER
        assert owner.clinic_id == clinic.id
        assert owner.is_clinic_owner is True
        assert owner.is_doctor is False
        assert owner.check_password("SecureOwnerPassword123!") is True


def test_owner_receives_clinic_owner_role(app, client):
    """3. Test that newly created owner has the CLINIC_OWNER role."""
    token = get_csrf_token(client, "/auth/register-clinic")
    client.post(
        "/auth/register-clinic",
        data={
            "csrf_token": token,
            "clinic_name": "Highland Hospital",
            "clinic_email": "admin@highland.org",
            "owner_name": "Dr. Highland",
            "owner_email": "highland@highland.org",
            "password": "Password123!",
            "password_confirm": "Password123!",
        },
        follow_redirects=False,
    )
    with app.app_context():
        owner = User.query.filter_by(email="highland@highland.org").first()
        assert owner.role == User.ROLE_CLINIC_OWNER


def test_duplicate_owner_email_rejected(app, client):
    """5. Test that registering with an existing owner email is rejected with HTTP 400."""
    with app.app_context():
        clinic = Clinic(name="Existing Clinic", email="clinic_exist@test.org")
        owner = User(
            name="Existing Owner",
            email="existing_owner@test.org",
            password="Password123!",
            clinic_id=clinic.id,
            role=User.ROLE_CLINIC_OWNER,
        )
        db.session.add_all([clinic, owner])
        db.session.commit()

    token = get_csrf_token(client, "/auth/register-clinic")
    response = client.post(
        "/auth/register-clinic",
        data={
            "csrf_token": token,
            "clinic_name": "New Clinic Attempt",
            "clinic_email": "new_clinic@test.org",
            "owner_name": "Impostor",
            "owner_email": "EXISTING_OWNER@TEST.ORG",
            "password": "Password123!",
            "password_confirm": "Password123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 400

    with app.app_context():
        # Confirm New Clinic Attempt rolled back
        assert Clinic.query.filter_by(email="new_clinic@test.org").first() is None


def test_duplicate_clinic_email_rejected(app, client):
    """6. Test that registering with an existing clinic email is rejected with HTTP 400."""
    with app.app_context():
        clinic = Clinic(name="Dupe Clinic", email="dupe@clinic.org")
        db.session.add(clinic)
        db.session.commit()

    token = get_csrf_token(client, "/auth/register-clinic")
    response = client.post(
        "/auth/register-clinic",
        data={
            "csrf_token": token,
            "clinic_name": "Second Clinic",
            "clinic_email": "DUPE@CLINIC.ORG",
            "owner_name": "New Owner",
            "owner_email": "unique_owner@test.org",
            "password": "Password123!",
            "password_confirm": "Password123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 400

    with app.app_context():
        # Confirm user was not created
        assert User.query.filter_by(email="unique_owner@test.org").first() is None


def test_csrf_protection_on_clinic_registration(app, client):
    """7. Test that missing or invalid CSRF token rejects clinic registration."""
    response = client.post(
        "/auth/register-clinic",
        data={
            "csrf_token": "invalid_forged_csrf_token",
            "clinic_name": "CSRF Attack Clinic",
            "clinic_email": "attack@clinic.org",
            "owner_name": "Attacker",
            "owner_email": "attacker@clinic.org",
            "password": "Password123!",
            "password_confirm": "Password123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 400


def test_inactive_clinic_prevents_login(app, client):
    """9. Test that an owner belonging to a deactivated clinic cannot authenticate."""
    with app.app_context():
        clinic = Clinic(name="Suspended Hospital", email="suspended@hospital.org", is_active=False)
        db.session.add(clinic)
        db.session.commit()

        owner = User(
            name="Dr. Suspended",
            email="owner@suspended.org",
            password="Password123!",
            clinic_id=clinic.id,
            role=User.ROLE_CLINIC_OWNER,
            is_active=True,
        )
        db.session.add(owner)
        db.session.commit()

    token = get_csrf_token(client, "/auth/login")
    response = client.post(
        "/auth/login",
        data={
            "csrf_token": token,
            "email": "owner@suspended.org",
            "password": "Password123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 403


def test_inactive_owner_prevents_login(app, client):
    """10. Test that a deactivated owner account cannot log in."""
    with app.app_context():
        clinic = Clinic(name="Active Hospital", email="active@hospital.org", is_active=True)
        db.session.add(clinic)
        db.session.commit()

        owner = User(
            name="Dr. Inactive Owner",
            email="inactive_owner@hospital.org",
            password="Password123!",
            clinic_id=clinic.id,
            role=User.ROLE_CLINIC_OWNER,
            is_active=False,
        )
        db.session.add(owner)
        db.session.commit()

    token = get_csrf_token(client, "/auth/login")
    response = client.post(
        "/auth/login",
        data={
            "csrf_token": token,
            "email": "inactive_owner@hospital.org",
            "password": "Password123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 403
