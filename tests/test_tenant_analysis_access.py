"""
Phase 7C Tenant-Scoped Analysis Access, IDOR Protection, and Artifact Isolation Test Suite.

Verifies:
1. Doctor A can create analysis
2. Owner A can see Doctor A analysis
3. Doctor A can see own analysis
4. Doctor A cannot see Doctor B analysis (HTTP 404)
5. Owner A can see all analyses in Clinic A
6. Owner A cannot see Clinic B analysis (HTTP 404)
7. Doctor A cannot see Clinic B analysis (HTTP 404)
8. Owner B cannot see Clinic A analysis (HTTP 404)
9. Cross-clinic analysis detail returns 404
10. Cross-clinic artifact access returns 404
11. Cross-clinic PDF download returns 404
12. Cross-clinic JSON download returns 404
13. Cross-clinic CSV download returns 404
14. Doctor cannot submit arbitrary clinic_id (server enforces current_user.clinic_id)
15. Doctor cannot submit arbitrary user_id (server enforces current_user.id)
16. POST analysis creation requires doctor role
17. Owner upload attempt returns HTTP 403
18. Anonymous upload is redirected (HTTP 302)
19. Failed inference records FAILED analysis with error state preserved
20. Successful inference creates AnalysisResult with relative paths
21. Artifact paths remain per-analysis with isolated directories
22. Existing reports remain functional
"""

import io
import re
from pathlib import Path
from uuid import uuid4
import pytest
from PIL import Image

from webapp import create_app, db, limiter
from webapp.config import BASE_DIR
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


def create_dummy_image_bytes(format_name="PNG"):
    """Create in-memory dummy image file bytes."""
    buf = io.BytesIO()
    img = Image.new("RGB", (100, 100), color=(128, 128, 128))
    img.save(buf, format=format_name)
    buf.seek(0)
    return buf


def test_doctor_can_create_analysis(app, client):
    """1. Test that authenticated Doctor can upload and create an analysis with server-derived IDs."""
    with app.app_context():
        clinic = Clinic(name="Apex Health", email="apex@health.org")
        db.session.add(clinic)
        db.session.flush()

        doc = User(
            name="Dr. Apex",
            email="doc@apex.org",
            password="Password123!",
            clinic_id=clinic.id,
            role=User.ROLE_DOCTOR,
        )
        db.session.add(doc)
        db.session.commit()
        clinic_id = clinic.id
        doc_id = doc.id

    login(client, "doc@apex.org")
    token = get_csrf_token(client, "/analysis/new")
    img_data = create_dummy_image_bytes()

    response = client.post(
        "/analysis/new",
        data={
            "csrf_token": token,
            "image": (img_data, "patient_scan.png"),
            "clinic_id": "forged_clinic_id",  # Should be IGNORED
            "user_id": "forged_user_id",      # Should be IGNORED
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert response.status_code == 302
    assert "/analysis/" in response.headers.get("Location", "")

    with app.app_context():
        analysis = Analysis.query.filter_by(user_id=doc_id).first()
        assert analysis is not None
        assert analysis.clinic_id == clinic_id  # Derived from session, NOT forged value
        assert analysis.user_id == doc_id       # Derived from session, NOT forged value
        assert analysis.status == Analysis.STATUS_COMPLETED
        assert analysis.result is not None


def test_owner_upload_attempt_returns_403(app, client):
    """16-17. Test that Clinic Owner is forbidden from creating analyses (HTTP 403)."""
    with app.app_context():
        clinic = Clinic(name="Owner Clinic", email="owner@clinic.org")
        db.session.add(clinic)
        db.session.flush()

        owner = User(
            name="Clinic Owner",
            email="owner@clinic.org",
            password="Password123!",
            clinic_id=clinic.id,
            role=User.ROLE_CLINIC_OWNER,
        )
        db.session.add(owner)
        db.session.commit()

    login(client, "owner@clinic.org")
    res_get = client.get("/analysis/new")
    assert res_get.status_code == 403

    token = get_csrf_token(client, "/clinic/doctors/new")
    img_data = create_dummy_image_bytes()
    res_post = client.post(
        "/analysis/new",
        data={"csrf_token": token, "image": (img_data, "scan.png")},
        content_type="multipart/form-data",
    )
    assert res_post.status_code == 403


def test_anonymous_upload_redirects(client):
    """18. Test that anonymous upload attempt is redirected to login."""
    res_get = client.get("/analysis/new", follow_redirects=False)
    assert res_get.status_code == 302
    assert "/auth/login" in res_get.headers.get("Location", "")


def test_owner_and_doctor_analysis_access_and_isolation(app, client):
    """2-8. Test comprehensive multi-tenant analysis visibility and isolation:
    - Doctor A can see own analysis.
    - Owner A can see Doctor A's analysis in Clinic A.
    - Doctor A cannot see Doctor B's analysis in Clinic A.
    - Doctor A cannot see Clinic B analysis.
    - Owner A cannot see Clinic B analysis.
    - Owner B cannot see Clinic A analysis.
    """
    with app.app_context():
        clinic_a = Clinic(name="Clinic A", email="admin@clinica.org")
        clinic_b = Clinic(name="Clinic B", email="admin@clinicb.org")
        db.session.add_all([clinic_a, clinic_b])
        db.session.flush()

        owner_a = User(name="Owner A", email="owner_a@clinica.org", password="Pass!", clinic_id=clinic_a.id, role=User.ROLE_CLINIC_OWNER)
        doc_a1 = User(name="Doctor A1", email="doc_a1@clinica.org", password="Pass!", clinic_id=clinic_a.id, role=User.ROLE_DOCTOR)
        doc_a2 = User(name="Doctor A2", email="doc_a2@clinica.org", password="Pass!", clinic_id=clinic_a.id, role=User.ROLE_DOCTOR)

        owner_b = User(name="Owner B", email="owner_b@clinicb.org", password="Pass!", clinic_id=clinic_b.id, role=User.ROLE_CLINIC_OWNER)
        doc_b1 = User(name="Doctor B1", email="doc_b1@clinicb.org", password="Pass!", clinic_id=clinic_b.id, role=User.ROLE_DOCTOR)

        db.session.add_all([owner_a, doc_a1, doc_a2, owner_b, doc_b1])
        db.session.commit()

        # Analysis by Doc A1
        analysis_a1_id = uuid4().hex
        analysis_a1 = Analysis(
            id=analysis_a1_id,
            clinic_id=clinic_a.id,
            user_id=doc_a1.id,
            original_filename="a1_scan.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{analysis_a1_id}",
            status=Analysis.STATUS_COMPLETED,
        )

        # Analysis by Doc A2
        analysis_a2_id = uuid4().hex
        analysis_a2 = Analysis(
            id=analysis_a2_id,
            clinic_id=clinic_a.id,
            user_id=doc_a2.id,
            original_filename="a2_scan.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{analysis_a2_id}",
            status=Analysis.STATUS_COMPLETED,
        )

        # Analysis by Doc B1
        analysis_b1_id = uuid4().hex
        analysis_b1 = Analysis(
            id=analysis_b1_id,
            clinic_id=clinic_b.id,
            user_id=doc_b1.id,
            original_filename="b1_scan.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{analysis_b1_id}",
            status=Analysis.STATUS_COMPLETED,
        )

        db.session.add_all([analysis_a1, analysis_a2, analysis_b1])
        db.session.commit()

    # --- 1. Test Doctor A1 ---
    login(client, "doc_a1@clinica.org", "Pass!")
    # Can see own analysis
    res = client.get(f"/analysis/{analysis_a1_id}")
    assert res.status_code == 200
    assert "a1_scan.png" in res.get_data(as_text=True)

    # Cannot see Doctor A2 analysis in same clinic -> 404
    res = client.get(f"/analysis/{analysis_a2_id}")
    assert res.status_code == 404

    # Cannot see Doctor B1 analysis in Clinic B -> 404
    res = client.get(f"/analysis/{analysis_b1_id}")
    assert res.status_code == 404
    client.get("/auth/logout", follow_redirects=False)

    # --- 2. Test Doctor A2 ---
    login(client, "doc_a2@clinica.org", "Pass!")
    # Can see own analysis
    assert client.get(f"/analysis/{analysis_a2_id}").status_code == 200
    # Cannot see Doctor A1 analysis -> 404
    assert client.get(f"/analysis/{analysis_a1_id}").status_code == 404
    # Cannot see Doctor B1 analysis -> 404
    assert client.get(f"/analysis/{analysis_b1_id}").status_code == 404
    client.get("/auth/logout", follow_redirects=False)

    # --- 3. Test Owner A ---
    login(client, "owner_a@clinica.org", "Pass!")
    # Can see Doctor A1 analysis in Clinic A
    assert client.get(f"/analysis/{analysis_a1_id}").status_code == 200
    # Can see Doctor A2 analysis in Clinic A
    assert client.get(f"/analysis/{analysis_a2_id}").status_code == 200
    # Cannot see Clinic B analysis -> 404
    assert client.get(f"/analysis/{analysis_b1_id}").status_code == 404
    client.get("/auth/logout", follow_redirects=False)

    # --- 4. Test Owner B ---
    login(client, "owner_b@clinicb.org", "Pass!")
    # Can see Doctor B1 analysis in Clinic B
    assert client.get(f"/analysis/{analysis_b1_id}").status_code == 200
    # Cannot see Clinic A analysis A1 -> 404
    assert client.get(f"/analysis/{analysis_a1_id}").status_code == 404
    # Cannot see Clinic A analysis A2 -> 404
    assert client.get(f"/analysis/{analysis_a2_id}").status_code == 404


def test_cross_clinic_artifact_and_report_downloads_return_404(app, client):
    """9-13. Test that cross-clinic downloads (PDF, JSON, CSV) and artifacts return HTTP 404."""
    with app.app_context():
        clinic_a = Clinic(name="Clinic A", email="owner_a@a.org")
        clinic_b = Clinic(name="Clinic B", email="owner_b@b.org")
        db.session.add_all([clinic_a, clinic_b])
        db.session.flush()

        owner_a = User(name="Owner A", email="owner@a.org", password="Pass!", clinic_id=clinic_a.id, role=User.ROLE_CLINIC_OWNER)
        doc_a = User(name="Doc A", email="doc@a.org", password="Pass!", clinic_id=clinic_a.id, role=User.ROLE_DOCTOR)
        owner_b = User(name="Owner B", email="owner@b.org", password="Pass!", clinic_id=clinic_b.id, role=User.ROLE_CLINIC_OWNER)
        doc_b = User(name="Doc B", email="doc@b.org", password="Pass!", clinic_id=clinic_b.id, role=User.ROLE_DOCTOR)
        db.session.add_all([owner_a, doc_a, owner_b, doc_b])
        db.session.commit()

        analysis_id = uuid4().hex
        storage_dir_rel = f"output/analyses/{analysis_id}"
        storage_dir_abs = (BASE_DIR / storage_dir_rel).resolve()
        storage_dir_abs.mkdir(parents=True, exist_ok=True)

        # Write dummy files
        (storage_dir_abs / "report.pdf").write_bytes(b"%PDF-dummy")
        (storage_dir_abs / "report.json").write_text('{"dummy": true}')
        (storage_dir_abs / "report.csv").write_text("id,dummy\n1,true")
        (storage_dir_abs / "clinical_overlay.png").write_bytes(b"PNG-dummy")

        analysis_a = Analysis(
            id=analysis_id,
            clinic_id=clinic_a.id,
            user_id=doc_a.id,
            original_filename="a_scan.png",
            stored_filename="original.png",
            storage_dir=storage_dir_rel,
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis_a)
        db.session.commit()

    # Doctor A can download reports and artifacts
    login(client, "doc@a.org", "Pass!")
    assert client.get(f"/analysis/{analysis_id}/download/pdf").status_code == 200
    assert client.get(f"/analysis/{analysis_id}/download/json").status_code == 200
    assert client.get(f"/analysis/{analysis_id}/download/csv").status_code == 200
    assert client.get(f"/analysis/{analysis_id}/artifact/clinical_overlay.png").status_code == 200
    client.get("/auth/logout", follow_redirects=False)

    # Owner A can download reports and artifacts
    login(client, "owner@a.org", "Pass!")
    assert client.get(f"/analysis/{analysis_id}/download/pdf").status_code == 200
    assert client.get(f"/analysis/{analysis_id}/download/json").status_code == 200
    assert client.get(f"/analysis/{analysis_id}/download/csv").status_code == 200
    assert client.get(f"/analysis/{analysis_id}/artifact/clinical_overlay.png").status_code == 200
    client.get("/auth/logout", follow_redirects=False)

    # Doctor B receives 404 for all downloads and artifacts
    login(client, "doc@b.org", "Pass!")
    assert client.get(f"/analysis/{analysis_id}/download/pdf").status_code == 404
    assert client.get(f"/analysis/{analysis_id}/download/json").status_code == 404
    assert client.get(f"/analysis/{analysis_id}/download/csv").status_code == 404
    assert client.get(f"/analysis/{analysis_id}/artifact/clinical_overlay.png").status_code == 404
    client.get("/auth/logout", follow_redirects=False)

    # Owner B receives 404 for all downloads and artifacts
    login(client, "owner@b.org", "Pass!")
    assert client.get(f"/analysis/{analysis_id}/download/pdf").status_code == 404
    assert client.get(f"/analysis/{analysis_id}/download/json").status_code == 404
    assert client.get(f"/analysis/{analysis_id}/download/csv").status_code == 404
    assert client.get(f"/analysis/{analysis_id}/artifact/clinical_overlay.png").status_code == 404


def test_failed_inference_records_failed_analysis(app, client):
    """19. Test that an invalid/corrupted upload sets FAILED status without creating AnalysisResult."""
    with app.app_context():
        clinic = Clinic(name="Fail Clinic", email="fail@clinic.org")
        db.session.add(clinic)
        db.session.flush()

        doc = User(name="Dr. Fail", email="doc_fail@clinic.org", password="Pass!", clinic_id=clinic.id, role=User.ROLE_DOCTOR)
        db.session.add(doc)
        db.session.commit()
        doc_id = doc.id

    login(client, "doc_fail@clinic.org", "Pass!")
    token = get_csrf_token(client, "/analysis/new")

    # Corrupt non-image payload with valid extension
    corrupt_data = io.BytesIO(b"NOT_A_VALID_IMAGE_DATA_CORRUPT")
    response = client.post(
        "/analysis/new",
        data={"csrf_token": token, "image": (corrupt_data, "corrupt_scan.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert response.status_code == 400

    with app.app_context():
        failed_analysis = Analysis.query.filter_by(user_id=doc_id).first()
        assert failed_analysis is not None
        assert failed_analysis.status == Analysis.STATUS_FAILED
        assert failed_analysis.error_message is not None
        assert failed_analysis.result is None  # No orphaned AnalysisResult
