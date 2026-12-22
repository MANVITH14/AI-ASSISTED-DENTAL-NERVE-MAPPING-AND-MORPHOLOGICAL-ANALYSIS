"""
Phase 7C End-to-End Multi-Tenant Isolation and Authorization Matrix Test Suite.

Verifies complete matrix across:
- Clinic A: Owner A, Doctor A1, Doctor A2
- Clinic B: Owner B, Doctor B1
- Analyses: A1_ANALYSIS, A2_ANALYSIS, B1_ANALYSIS

Matrix verification:
- History list visibility
- Analysis detail view (200 vs 404)
- Artifact rendering (200 vs 404)
- PDF report download (200 vs 404)
- JSON report download (200 vs 404)
- CSV report download (200 vs 404)
"""

import re
from uuid import uuid4
import pytest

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


def test_multitenant_matrix_e2e(app, client):
    """Execute full cross-tenant and cross-practitioner access matrix."""
    with app.app_context():
        clinic_a = Clinic(name="Metropolitan Dental Center", email="admin@metro.org")
        clinic_b = Clinic(name="Sunrise Regional Hospital", email="admin@sunrise.org")
        db.session.add_all([clinic_a, clinic_b])
        db.session.flush()

        # Clinic A users
        owner_a = User(name="Owner Alice", email="owner_a@metro.org", password="Pass!", clinic_id=clinic_a.id, role=User.ROLE_CLINIC_OWNER)
        doc_a1 = User(name="Dr. Aaron", email="doc_a1@metro.org", password="Pass!", clinic_id=clinic_a.id, role=User.ROLE_DOCTOR)
        doc_a2 = User(name="Dr. Amy", email="doc_a2@metro.org", password="Pass!", clinic_id=clinic_a.id, role=User.ROLE_DOCTOR)

        # Clinic B users
        owner_b = User(name="Owner Bob", email="owner_b@sunrise.org", password="Pass!", clinic_id=clinic_b.id, role=User.ROLE_CLINIC_OWNER)
        doc_b1 = User(name="Dr. Brian", email="doc_b1@sunrise.org", password="Pass!", clinic_id=clinic_b.id, role=User.ROLE_DOCTOR)

        db.session.add_all([owner_a, doc_a1, doc_a2, owner_b, doc_b1])
        db.session.commit()

        # Helper to create mock analysis on disk & db
        def create_analysis_fixture(analysis_id, clinic_id, user_id, filename):
            s_rel = f"output/analyses/{analysis_id}"
            s_abs = (BASE_DIR / s_rel).resolve()
            s_abs.mkdir(parents=True, exist_ok=True)
            (s_abs / "report.pdf").write_bytes(b"%PDF-report")
            (s_abs / "report.json").write_text('{"status": "ok"}')
            (s_abs / "report.csv").write_text("id,val\n1,2")
            (s_abs / "clinical_overlay.png").write_bytes(b"PNG-overlay")
            (s_abs / "original.png").write_bytes(b"PNG-orig")

            analysis = Analysis(
                id=analysis_id,
                clinic_id=clinic_id,
                user_id=user_id,
                original_filename=filename,
                stored_filename="original.png",
                storage_dir=s_rel,
                status=Analysis.STATUS_COMPLETED,
            )
            result = AnalysisResult(
                id=uuid4().hex,
                analysis_id=analysis_id,
                canal_detected=True,
                tooth_detected=True,
                measurement_available=True,
                distance_pixels=45.2,
                pdf_path=f"{s_rel}/report.pdf",
                json_path=f"{s_rel}/report.json",
                csv_path=f"{s_rel}/report.csv",
                overlay_path=f"{s_rel}/clinical_overlay.png",
            )
            db.session.add_all([analysis, result])
            return analysis

        id_a1 = uuid4().hex
        id_a2 = uuid4().hex
        id_b1 = uuid4().hex

        create_analysis_fixture(id_a1, clinic_a.id, doc_a1.id, "aaron_xray.png")
        create_analysis_fixture(id_a2, clinic_a.id, doc_a2.id, "amy_xray.png")
        create_analysis_fixture(id_b1, clinic_b.id, doc_b1.id, "brian_xray.png")
        db.session.commit()

    endpoints = [
        lambda aid: f"/analysis/{aid}",
        lambda aid: f"/analysis/{aid}/artifact/clinical_overlay.png",
        lambda aid: f"/analysis/{aid}/download/pdf",
        lambda aid: f"/analysis/{aid}/download/json",
        lambda aid: f"/analysis/{aid}/download/csv",
    ]

    # --- 1. OWNER A: Access to A1 (200), A2 (200), B1 (404) ---
    login(client, "owner_a@metro.org", "Pass!")
    res_hist = client.get("/history")
    html_hist = res_hist.get_data(as_text=True)
    assert "aaron_xray.png" in html_hist
    assert "amy_xray.png" in html_hist
    assert "brian_xray.png" not in html_hist

    for ep in endpoints:
        assert client.get(ep(id_a1)).status_code == 200
        assert client.get(ep(id_a2)).status_code == 200
        assert client.get(ep(id_b1)).status_code == 404
    client.get("/auth/logout", follow_redirects=False)

    # --- 2. DOCTOR A1: Access to A1 (200), A2 (404), B1 (404) ---
    login(client, "doc_a1@metro.org", "Pass!")
    res_hist = client.get("/history")
    html_hist = res_hist.get_data(as_text=True)
    assert "aaron_xray.png" in html_hist
    assert "amy_xray.png" not in html_hist
    assert "brian_xray.png" not in html_hist

    for ep in endpoints:
        assert client.get(ep(id_a1)).status_code == 200
        assert client.get(ep(id_a2)).status_code == 404
        assert client.get(ep(id_b1)).status_code == 404
    client.get("/auth/logout", follow_redirects=False)

    # --- 3. DOCTOR A2: Access to A2 (200), A1 (404), B1 (404) ---
    login(client, "doc_a2@metro.org", "Pass!")
    res_hist = client.get("/history")
    html_hist = res_hist.get_data(as_text=True)
    assert "amy_xray.png" in html_hist
    assert "aaron_xray.png" not in html_hist
    assert "brian_xray.png" not in html_hist

    for ep in endpoints:
        assert client.get(ep(id_a2)).status_code == 200
        assert client.get(ep(id_a1)).status_code == 404
        assert client.get(ep(id_b1)).status_code == 404
    client.get("/auth/logout", follow_redirects=False)

    # --- 4. OWNER B: Access to B1 (200), A1 (404), A2 (404) ---
    login(client, "owner_b@sunrise.org", "Pass!")
    res_hist = client.get("/history")
    html_hist = res_hist.get_data(as_text=True)
    assert "brian_xray.png" in html_hist
    assert "aaron_xray.png" not in html_hist
    assert "amy_xray.png" not in html_hist

    for ep in endpoints:
        assert client.get(ep(id_b1)).status_code == 200
        assert client.get(ep(id_a1)).status_code == 404
        assert client.get(ep(id_a2)).status_code == 404
    client.get("/auth/logout", follow_redirects=False)

    # --- 5. DOCTOR B1: Access to B1 (200), A1 (404), A2 (404) ---
    login(client, "doc_b1@sunrise.org", "Pass!")
    res_hist = client.get("/history")
    html_hist = res_hist.get_data(as_text=True)
    assert "brian_xray.png" in html_hist
    assert "aaron_xray.png" not in html_hist
    assert "amy_xray.png" not in html_hist

    for ep in endpoints:
        assert client.get(ep(id_b1)).status_code == 200
        assert client.get(ep(id_a1)).status_code == 404
        assert client.get(ep(id_a2)).status_code == 404
