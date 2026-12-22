"""
Phase 7B Doctor Provisioning, Management, and Tenant Isolation Test Suite.

Verifies:
1. Owner can provision a doctor
2. Provisioned doctor receives DOCTOR role
3. Doctor belongs to owner's clinic
4. Duplicate doctor email is rejected
5. Doctor roster displays strictly same-clinic doctors
6. Owner can deactivate a doctor
7. Owner can reactivate a doctor
8. Deactivated doctor cannot log in (HTTP 403)
9. Doctor cannot access doctor-management routes (HTTP 403)
10. Doctor cannot create another doctor (HTTP 403)
11. Server forces doctor.clinic_id = current_user.clinic_id
12. Owner cannot manage or toggle another clinic's doctor (HTTP 404)
13. Historical analyses remain after doctor deactivation
14. Cross-tenant doctor lookup returns HTTP 404
"""

import io
import re
from uuid import uuid4
import pytest

from webapp import create_app, db, limiter
from webapp.models import Clinic, User, Analysis, AnalysisResult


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
    assert response.status_code == 302, f"Login failed for {email} with status {response.status_code}"


def test_owner_can_create_doctor(app, client):
    """1-3. Test that Clinic Owner can provision a Doctor with role DOCTOR in their clinic."""
    with app.app_context():
        clinic = Clinic(name="Apex Medical", email="admin@apexmed.org")
        db.session.add(clinic)
        db.session.flush()

        owner = User(
            name="Dr. Apex Owner",
            email="owner@apexmed.org",
            password="OwnerPassword123!",
            clinic_id=clinic.id,
            role=User.ROLE_CLINIC_OWNER,
        )
        db.session.add(owner)
        db.session.commit()
        clinic_id = clinic.id

    login(client, "owner@apexmed.org", "OwnerPassword123!")
    token = get_csrf_token(client, "/clinic/doctors/new")
    response = client.post(
        "/clinic/doctors/new",
        data={
            "csrf_token": token,
            "name": "Dr. Marcus Vance",
            "email": "MARCUS.VANCE@APEXMED.ORG",
            "specialty": "Maxillofacial Radiologist",
            "license_number": "DENT-LIC-9011",
            "password": "DoctorPassword123!",
            "password_confirm": "DoctorPassword123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 302
    assert "/clinic/doctors" in response.headers.get("Location", "")

    with app.app_context():
        doctor = User.query.filter_by(email="marcus.vance@apexmed.org").first()
        assert doctor is not None
        assert doctor.name == "Dr. Marcus Vance"
        assert doctor.role == User.ROLE_DOCTOR
        assert doctor.clinic_id == clinic_id
        assert doctor.is_doctor is True
        assert doctor.is_clinic_owner is False
        assert doctor.specialty == "Maxillofacial Radiologist"
        assert doctor.license_number == "DENT-LIC-9011"
        assert doctor.check_password("DoctorPassword123!") is True


def test_duplicate_doctor_email_rejected(app, client):
    """4. Test that provisioning a doctor with an already existing email fails."""
    with app.app_context():
        clinic = Clinic(name="Care Clinic", email="admin@care.org")
        db.session.add(clinic)
        db.session.flush()

        owner = User(name="Owner", email="owner@care.org", password="Pass!", clinic_id=clinic.id, role=User.ROLE_CLINIC_OWNER)
        existing_doc = User(name="Doc", email="existing_doc@care.org", password="Pass!", clinic_id=clinic.id, role=User.ROLE_DOCTOR)
        db.session.add_all([owner, existing_doc])
        db.session.commit()

    login(client, "owner@care.org", "Pass!")
    token = get_csrf_token(client, "/clinic/doctors/new")
    response = client.post(
        "/clinic/doctors/new",
        data={
            "csrf_token": token,
            "name": "Another Doc",
            "email": "EXISTING_DOC@CARE.ORG",
            "password": "Password123!",
            "password_confirm": "Password123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 400


def test_doctor_list_shows_only_same_clinic(app, client):
    """5. Test that the doctor roster renders only doctors from the owner's clinic."""
    with app.app_context():
        clinic_a = Clinic(name="Clinic Alpha", email="admin@alpha.org")
        clinic_b = Clinic(name="Clinic Beta", email="admin@beta.org")
        db.session.add_all([clinic_a, clinic_b])
        db.session.flush()

        owner_a = User(name="Owner A", email="owner_a@alpha.org", password="Pass!", clinic_id=clinic_a.id, role=User.ROLE_CLINIC_OWNER)
        doc_a = User(name="Dr. Alpha Doc", email="doc_a@alpha.org", password="Pass!", clinic_id=clinic_a.id, role=User.ROLE_DOCTOR)
        doc_b = User(name="Dr. Beta Doc", email="doc_b@beta.org", password="Pass!", clinic_id=clinic_b.id, role=User.ROLE_DOCTOR)
        db.session.add_all([owner_a, doc_a, doc_b])
        db.session.commit()

    login(client, "owner_a@alpha.org", "Pass!")
    response = client.get("/clinic/doctors")
    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "Dr. Alpha Doc" in html
    assert "doc_a@alpha.org" in html
    assert "Dr. Beta Doc" not in html
    assert "doc_b@beta.org" not in html


def test_owner_can_deactivate_and_reactivate_doctor(app, client):
    """6-8. Test deactivating and reactivating a doctor and verifying login restrictions."""
    with app.app_context():
        clinic = Clinic(name="Toggle Clinic", email="admin@toggle.org")
        db.session.add(clinic)
        db.session.flush()

        owner = User(name="Owner", email="owner@toggle.org", password="Pass!", clinic_id=clinic.id, role=User.ROLE_CLINIC_OWNER)
        doc = User(name="Dr. Toggle", email="toggle_doc@toggle.org", password="DoctorPassword123!", clinic_id=clinic.id, role=User.ROLE_DOCTOR)
        db.session.add_all([owner, doc])
        db.session.commit()
        doc_id = doc.id

    # 1. Owner logs in and deactivates doctor
    login(client, "owner@toggle.org", "Pass!")
    token = get_csrf_token(client, "/clinic/doctors/new")
    resp_deact = client.post(f"/clinic/doctors/{doc_id}/toggle", data={"csrf_token": token}, follow_redirects=False)
    assert resp_deact.status_code == 302

    with app.app_context():
        doc_updated = db.session.get(User, doc_id)
        assert doc_updated.is_active is False

    # Owner logs out
    client.get("/auth/logout", follow_redirects=False)

    # 2. Deactivated doctor attempts login -> HTTP 403
    tok_doc = get_csrf_token(client, "/auth/login")
    resp_login = client.post(
        "/auth/login",
        data={"csrf_token": tok_doc, "email": "toggle_doc@toggle.org", "password": "DoctorPassword123!"},
        follow_redirects=False,
    )
    assert resp_login.status_code == 403

    # 3. Owner logs back in and reactivates doctor
    login(client, "owner@toggle.org", "Pass!")
    token2 = get_csrf_token(client, "/clinic/doctors/new")
    resp_react = client.post(f"/clinic/doctors/{doc_id}/toggle", data={"csrf_token": token2}, follow_redirects=False)
    assert resp_react.status_code == 302

    with app.app_context():
        doc_reactivated = db.session.get(User, doc_id)
        assert doc_reactivated.is_active is True

    # Owner logs out
    client.get("/auth/logout", follow_redirects=False)

    # 4. Reactivated doctor logs in successfully -> HTTP 302
    login(client, "toggle_doc@toggle.org", "DoctorPassword123!")


def test_doctor_cannot_access_doctor_management(app, client):
    """9-10. Test that a doctor attempting to access /clinic/doctors receives HTTP 403."""
    with app.app_context():
        clinic = Clinic(name="Access Clinic", email="admin@access.org")
        db.session.add(clinic)
        db.session.flush()

        doc = User(name="Dr. Regular", email="regular@access.org", password="Pass!", clinic_id=clinic.id, role=User.ROLE_DOCTOR)
        db.session.add(doc)
        db.session.commit()

    login(client, "regular@access.org", "Pass!")

    # Attempt to access doctor list
    r1 = client.get("/clinic/doctors")
    assert r1.status_code == 403

    # Attempt to access doctor creation form
    r2 = client.get("/clinic/doctors/new")
    assert r2.status_code == 403

    # Attempt to post new doctor with valid CSRF token
    token = get_csrf_token(client, "/analysis/new")
    r3 = client.post(
        "/clinic/doctors/new",
        data={
            "csrf_token": token,
            "name": "Hacker",
            "email": "hacker@access.org",
            "password": "Password123!",
            "password_confirm": "Password123!",
        },
    )
    assert r3.status_code == 403


def test_owner_cannot_manage_another_clinic_doctor(app, client):
    """12 & 14. Test that Owner A cannot toggle Doctor B from Clinic B (returns HTTP 404)."""
    with app.app_context():
        clinic_a = Clinic(name="Clinic A", email="owner_a@a.org")
        clinic_b = Clinic(name="Clinic B", email="owner_b@b.org")
        db.session.add_all([clinic_a, clinic_b])
        db.session.flush()

        owner_a = User(name="Owner A", email="owner@a.org", password="Pass!", clinic_id=clinic_a.id, role=User.ROLE_CLINIC_OWNER)
        doc_b = User(name="Dr. B", email="doc@b.org", password="Pass!", clinic_id=clinic_b.id, role=User.ROLE_DOCTOR)
        db.session.add_all([owner_a, doc_b])
        db.session.commit()
        doc_b_id = doc_b.id

    login(client, "owner@a.org", "Pass!")
    token = get_csrf_token(client, "/clinic/doctors/new")

    # Attempt to toggle Doctor B
    response = client.post(f"/clinic/doctors/{doc_b_id}/toggle", data={"csrf_token": token}, follow_redirects=False)
    assert response.status_code == 404

    with app.app_context():
        # Confirm Doctor B remained active and unchanged
        doc_b_check = db.session.get(User, doc_b_id)
        assert doc_b_check.is_active is True


def test_historical_analyses_remain_after_doctor_deactivation(app, client):
    """13. Test that deactivating a doctor preserves all historical analyses and results."""
    with app.app_context():
        clinic = Clinic(name="Preserve Clinic", email="admin@preserve.org")
        db.session.add(clinic)
        db.session.flush()

        owner = User(name="Owner", email="owner@preserve.org", password="Pass!", clinic_id=clinic.id, role=User.ROLE_CLINIC_OWNER)
        doc = User(name="Dr. Historical", email="history_doc@preserve.org", password="Pass!", clinic_id=clinic.id, role=User.ROLE_DOCTOR)
        db.session.add_all([owner, doc])
        db.session.commit()

        analysis_id = uuid4().hex
        analysis = Analysis(
            id=analysis_id,
            clinic_id=clinic.id,
            user_id=doc.id,
            original_filename="historic_xray.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{analysis_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis)

        result = AnalysisResult(
            id=uuid4().hex,
            analysis_id=analysis_id,
            canal_detected=True,
            tooth_detected=True,
            measurement_available=True,
            distance_pixels=52.1,
        )
        db.session.add(result)
        db.session.commit()
        doc_id = doc.id

    login(client, "owner@preserve.org", "Pass!")
    token = get_csrf_token(client, "/clinic/doctors/new")
    client.post(f"/clinic/doctors/{doc_id}/toggle", data={"csrf_token": token}, follow_redirects=False)

    with app.app_context():
        preserved = db.session.get(Analysis, analysis_id)
        assert preserved is not None
        assert preserved.status == Analysis.STATUS_COMPLETED
        assert preserved.result.canal_detected is True
        assert preserved.result.distance_pixels == 52.1
        assert preserved.user.is_active is False
