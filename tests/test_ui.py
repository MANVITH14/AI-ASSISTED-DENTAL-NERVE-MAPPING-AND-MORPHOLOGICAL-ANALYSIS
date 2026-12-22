"""
Phase 4 Modern Medical UI and Template Rendering Test Suite.

Verifies:
1. Login page renders cleanly with clinical styles and CSRF token.
2. Signup page renders with practitioner form fields.
3. Dashboard requires authentication (redirects anonymous users).
4. Authenticated dashboard displays clinician metrics, welcome banner, and CTA.
5. Upload page renders drag-and-drop zone and clinical disclaimers.
6. User profile view renders account details for authenticated users.
7. Static CSS and JS assets are served with HTTP 200.
8. Analysis detail view renders hero visualization, legend, metrics, and report downloads.
9. Ownership isolation is maintained (User B receives 404 for User A analysis detail).
"""

import io
import re
from pathlib import Path

import pytest

from webapp import create_app, db, limiter
from webapp.config import BASE_DIR
from webapp.models import Analysis, AnalysisResult, User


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
    """Fetch GET form and extract rendered CSRF token."""
    response = client.get(url)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    match = re.search(r'name="csrf_token" [^>]*value="([^"]+)"', html)
    if not match:
        match = re.search(r'value="([^"]+)" [^>]*name="csrf_token"', html)
    assert match, f"Could not find CSRF token for {url}"
    return match.group(1)


def login_client(client, email: str, password: str = "Password123!"):
    """Authenticate client session."""
    token = get_csrf_token(client, "/auth/login")
    response = client.post(
        "/auth/login",
        data={"csrf_token": token, "email": email, "password": password},
        follow_redirects=False,
    )
    assert response.status_code == 302


def test_login_page_renders(client):
    """1. Login page renders cleanly with clinical layout."""
    res = client.get("/auth/login")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Clinical Sign In" in html
    assert "Dental Nerve AI" in html
    assert "name=\"csrf_token\"" in html
    assert "style.css" in html


def test_signup_page_renders(client):
    """2. Signup page renders with practitioner registration fields."""
    res = client.get("/auth/signup")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Practitioner Registration" in html
    assert "Create Clinician Account" in html
    assert "name=\"csrf_token\"" in html


def test_dashboard_requires_authentication(client):
    """3. Dashboard and root URLs require authentication."""
    res_dash = client.get("/dashboard", follow_redirects=False)
    assert res_dash.status_code == 302
    assert "/auth/login" in res_dash.headers.get("Location", "")

    res_root = client.get("/", follow_redirects=False)
    assert res_root.status_code == 302
    assert "/auth/login" in res_root.headers.get("Location", "")


def test_authenticated_dashboard_renders(app, client):
    """4. Authenticated dashboard displays metrics and clinical welcome."""
    with app.app_context():
        user = User(name="Dr. Sarah Connor", email="sarah@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "sarah@clinic.org")
    res = client.get("/dashboard")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Welcome, Dr. Sarah Connor" in html
    assert "Mandibular Canal &amp; Tooth–Canal Assessment" in html or "Mandibular Canal & Tooth" in html
    assert "Total Analyses" in html
    assert "+ New Analysis" in html


def test_new_analysis_page_renders(app, client):
    """5. New analysis page renders drag-and-drop dropzone and disclaimers."""
    with app.app_context():
        user = User(name="Dr. Upload Test", email="upload@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "upload@clinic.org")
    res = client.get("/analysis/new")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "New Panoramic X-ray Analysis" in html
    assert "dropzone" in html
    assert "16 MB" in html
    assert "Clinical Disclaimer" in html


def test_profile_page_renders(app, client):
    """6. User profile displays account information."""
    with app.app_context():
        user = User(name="Dr. Profile Test", email="prof@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "prof@clinic.org")
    res = client.get("/profile")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Dr. Profile Test" in html
    assert "prof@clinic.org" in html
    assert "Active Clinician" in html


def test_static_assets_served(client):
    """7. CSS and JavaScript assets are accessible and valid."""
    res_css = client.get("/static/css/style.css")
    assert res_css.status_code == 200
    assert "--primary:" in res_css.get_data(as_text=True)

    res_js = client.get("/static/js/main.js")
    assert res_js.status_code == 200
    assert "dropzone" in res_js.get_data(as_text=True)


def test_analysis_detail_renders_for_owner(app, client):
    """8. Analysis detail page renders hero visualization, legend, and metrics for owner."""
    target_id = "d0000000000000000000000000000001"
    with app.app_context():
        user = User(name="Dr. Detail Test", email="detail@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

        analysis = Analysis(
            id=target_id,
            user_id=user.id,
            original_filename="sample_opg.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis)

        result = AnalysisResult(
            id="r00000000000000000000000000000001",
            analysis_id=target_id,
            canal_detected=True,
            tooth_detected=True,
            measurement_available=True,
            distance_pixels=48.25,
            tooth_centerline_distance_pixels=56.12,
            overlay_path=f"output/analyses/{target_id}/clinical_overlay.png",
            canal_mask_path=f"output/analyses/{target_id}/canal_mask.png",
            tooth_mask_path=f"output/analyses/{target_id}/tooth_mask.png",
            centerline_path=f"output/analyses/{target_id}/centerline.png",
            distance_path=f"output/analyses/{target_id}/distance.png",
            pdf_path=f"output/analyses/{target_id}/report.pdf",
            json_path=f"output/analyses/{target_id}/report.json",
            csv_path=f"output/analyses/{target_id}/report.csv",
        )
        result.set_detection_summary({"Mandibular Canal": 1, "Crown": 2})
        result.set_clinical_summary({"recommendation": "Proceed with standard review."})
        result.set_morphology([{"Canal Length (Pixels)": 280.5, "tortuosity": 1.15}])
        db.session.add(result)
        db.session.commit()

        # Create dummy artifacts
        dir_abs = (BASE_DIR / analysis.storage_dir).resolve()
        dir_abs.mkdir(parents=True, exist_ok=True)
        (dir_abs / "original.png").write_bytes(b"dummy image")
        (dir_abs / "clinical_overlay.png").write_bytes(b"dummy overlay")
        (dir_abs / "report.pdf").write_bytes(b"%PDF-1.4 mock")

    login_client(client, "detail@clinic.org")
    res = client.get(f"/analysis/{target_id}")
    assert res.status_code == 200
    html = res.get_data(as_text=True)

    assert "sample_opg.png" in html
    assert "Final AI-Assisted Clinical Visualization" in html
    assert "Blue = Mandibular Canal (IAN)" in html
    assert "Mandibular Canal" in html
    assert "Detected" in html
    assert "48.25" in html
    assert "Download PDF Clinical Report" in html


def test_analysis_detail_inaccessible_to_other_users(app, client):
    """9. User B cannot view User A's analysis detail (returns 404)."""
    target_id = "d0000000000000000000000000000002"
    with app.app_context():
        user_a = User(name="User A", email="ua_detail@clinic.org", password="Password123!")
        user_b = User(name="User B", email="ub_detail@clinic.org", password="Password123!")
        db.session.add_all([user_a, user_b])
        db.session.commit()

        analysis_a = Analysis(
            id=target_id,
            user_id=user_a.id,
            original_filename="secret.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis_a)
        db.session.commit()

    login_client(client, "ub_detail@clinic.org")
    res = client.get(f"/analysis/{target_id}")
    assert res.status_code == 404
