"""
Phase 5 Analysis History and Secure Report Access Test Suite.

Verifies:
1. Anonymous user cannot access /history (redirects to login).
2. Authenticated user can access /history (HTTP 200).
3. User sees only their own Analysis records.
4. User A cannot see User B's analyses in history.
5. Safe server-side pagination works (page 1 and page 2).
6. Empty history renders the friendly medical empty state.
7. Completed analysis appears with canal, tooth, and distance findings.
8. Failed analysis appears safely without internal technical exposure.
9. Processing analysis displays non-blocking progress state.
10. View action links directly to the secure /analysis/<id> route.
11. PDF download works for the authenticated analysis owner.
12. JSON download works for the authenticated analysis owner.
13. CSV download works for the authenticated analysis owner.
14. Another authenticated user cannot download User A's reports (HTTP 404).
15. Existing analysis-detail ownership authorization is strictly maintained.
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
    """Authenticate a test client session."""
    token = get_csrf_token(client, "/auth/login")
    response = client.post(
        "/auth/login",
        data={"csrf_token": token, "email": email, "password": password},
        follow_redirects=False,
    )
    assert response.status_code == 302


# --------------------------------------------------------------------------
# History Tests
# --------------------------------------------------------------------------

def test_anonymous_user_cannot_access_history(client):
    """1. Anonymous request to /history must redirect to /auth/login."""
    res = client.get("/history", follow_redirects=False)
    assert res.status_code == 302
    assert "/auth/login" in res.headers.get("Location", "")


def test_authenticated_user_can_access_history(app, client):
    """2. Authenticated clinician can load /history with HTTP 200."""
    with app.app_context():
        user = User(name="Dr. Hist User", email="hist@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "hist@clinic.org")
    res = client.get("/history")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Analysis History" in html
    assert "Archived Clinical Scans" in html


def test_user_sees_only_own_analyses(app, client):
    """3. User sees only their own Analysis records in the history view."""
    with app.app_context():
        user = User(name="Dr. Owner", email="owner@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

        a1 = Analysis(
            id="h0000000000000000000000000000001",
            user_id=user.id,
            original_filename="my_patient_scan.png",
            stored_filename="original.png",
            storage_dir="output/analyses/h0000000000000000000000000000001",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(a1)
        db.session.commit()

    login_client(client, "owner@clinic.org")
    res = client.get("/history")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "my_patient_scan.png" in html


def test_user_a_cannot_see_user_b_analysis(app):
    """4. User A cannot see User B's analyses in /history."""
    with app.app_context():
        user_a = User(name="Dr. User A", email="usera_hist@clinic.org", password="Password123!")
        user_b = User(name="Dr. User B", email="userb_hist@clinic.org", password="Password123!")
        db.session.add_all([user_a, user_b])
        db.session.commit()

        # Analysis belonging exclusively to User B
        a_b = Analysis(
            id="h0000000000000000000000000000002",
            user_id=user_b.id,
            original_filename="user_b_confidential_xray.png",
            stored_filename="original.png",
            storage_dir="output/analyses/h0000000000000000000000000000002",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(a_b)
        db.session.commit()

    # Client logged in as User A
    client_a = app.test_client()
    login_client(client_a, "usera_hist@clinic.org")

    res = client_a.get("/history")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "user_b_confidential_xray.png" not in html


def test_pagination_works(app, client):
    """5. Server-side pagination splits analyses into 20 per page."""
    with app.app_context():
        user = User(name="Dr. Paginator", email="page@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

        # Create 25 analyses
        for i in range(25):
            a = Analysis(
                id=f"page_test_{i:028d}",
                user_id=user.id,
                original_filename=f"scan_batch_{i:02d}.png",
                stored_filename="original.png",
                storage_dir=f"output/analyses/page_test_{i:028d}",
                status=Analysis.STATUS_COMPLETED,
            )
            db.session.add(a)
        db.session.commit()

    login_client(client, "page@clinic.org")

    # Page 1 should contain 20 items
    res_p1 = client.get("/history?page=1")
    assert res_p1.status_code == 200
    html_p1 = res_p1.get_data(as_text=True)
    assert "Page <strong>1</strong> of <strong>2</strong>" in html_p1
    assert "Next &rarr;" in html_p1

    # Page 2 should contain the remaining 5 items
    res_p2 = client.get("/history?page=2")
    assert res_p2.status_code == 200
    html_p2 = res_p2.get_data(as_text=True)
    assert "Page <strong>2</strong> of <strong>2</strong>" in html_p2
    assert "&larr; Previous" in html_p2


def test_empty_history_renders_correctly(app, client):
    """6. Empty history renders the medical empty state with call to action."""
    with app.app_context():
        user = User(name="Dr. New User", email="newuser@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "newuser@clinic.org")
    res = client.get("/history")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "No analyses yet" in html
    assert "Upload a panoramic X-ray to start your first AI-assisted analysis." in html
    assert "+ New Analysis" in html


def test_completed_analysis_appears_correctly(app, client):
    """7. Completed analysis shows canal detection, tooth detection, and distance."""
    target_id = "h0000000000000000000000000000007"
    with app.app_context():
        user = User(name="Dr. Completed", email="comp@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

        a = Analysis(
            id=target_id,
            user_id=user.id,
            original_filename="completed_scan.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(a)

        r = AnalysisResult(
            id="res00000000000000000000000000007",
            analysis_id=target_id,
            canal_detected=True,
            tooth_detected=True,
            measurement_available=True,
            distance_pixels=42.18,
            tooth_centerline_distance_pixels=50.22,
            overlay_path=f"output/analyses/{target_id}/clinical_overlay.png",
            canal_mask_path=f"output/analyses/{target_id}/canal_mask.png",
            tooth_mask_path=f"output/analyses/{target_id}/tooth_mask.png",
            centerline_path=f"output/analyses/{target_id}/centerline.png",
            distance_path=f"output/analyses/{target_id}/distance.png",
            pdf_path=f"output/analyses/{target_id}/report.pdf",
            json_path=f"output/analyses/{target_id}/report.json",
            csv_path=f"output/analyses/{target_id}/report.csv",
        )
        db.session.add(r)
        db.session.commit()

    login_client(client, "comp@clinic.org")
    res = client.get("/history")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "completed_scan.png" in html
    assert "COMPLETED" in html
    assert "Detected" in html
    assert "42.18 px" in html


def test_failed_analysis_appears_correctly(app, client):
    """8. Failed analysis displays FAILED badge without internal stack traces."""
    target_id = "h0000000000000000000000000000008"
    with app.app_context():
        user = User(name="Dr. Failed Check", email="failed@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

        a = Analysis(
            id=target_id,
            user_id=user.id,
            original_filename="corrupted_scan.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_FAILED,
            error_message="Image resolution is too low for segmentation.",
        )
        db.session.add(a)
        db.session.commit()

    login_client(client, "failed@clinic.org")
    res = client.get("/history")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "corrupted_scan.png" in html
    assert "FAILED" in html
    # Ensure raw Python stack traces are not leaked
    assert "Traceback" not in html
    assert "Exception" not in html


def test_processing_analysis_appears_correctly(app, client):
    """9. Processing analysis displays non-blocking state in history."""
    target_id = "h0000000000000000000000000000009"
    with app.app_context():
        user = User(name="Dr. Proc Check", email="proc@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

        a = Analysis(
            id=target_id,
            user_id=user.id,
            original_filename="running_scan.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_PROCESSING,
        )
        db.session.add(a)
        db.session.commit()

    login_client(client, "proc@clinic.org")
    res = client.get("/history")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "running_scan.png" in html
    assert "PROCESSING" in html


def test_view_action_points_to_correct_analysis(app, client):
    """10. View button links to /analysis/<id>."""
    target_id = "h0000000000000000000000000000010"
    with app.app_context():
        user = User(name="Dr. Link Check", email="link@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

        a = Analysis(
            id=target_id,
            user_id=user.id,
            original_filename="view_scan.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(a)
        db.session.commit()

    login_client(client, "link@clinic.org")
    res = client.get("/history")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert f"/analysis/{target_id}" in html


def test_pdf_download_works_for_owner(app, client):
    """11. PDF report download works for the authenticated analysis owner."""
    target_id = "h0000000000000000000000000000011"
    with app.app_context():
        user = User(name="Dr. PDF Owner", email="pdfowner@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

        a = Analysis(
            id=target_id,
            user_id=user.id,
            original_filename="pdf_scan.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(a)
        db.session.commit()

        dir_abs = (BASE_DIR / a.storage_dir).resolve()
        dir_abs.mkdir(parents=True, exist_ok=True)
        (dir_abs / "report.pdf").write_bytes(b"%PDF-1.4 Mock PDF Stream")

    login_client(client, "pdfowner@clinic.org")
    res = client.get(f"/analysis/{target_id}/download/pdf")
    assert res.status_code == 200
    assert res.mimetype == "application/pdf"
    assert b"%PDF-1.4" in res.data


def test_json_download_works_for_owner(app, client):
    """12. JSON report download works for the authenticated analysis owner."""
    target_id = "h0000000000000000000000000000012"
    with app.app_context():
        user = User(name="Dr. JSON Owner", email="jsonowner@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

        a = Analysis(
            id=target_id,
            user_id=user.id,
            original_filename="json_scan.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(a)
        db.session.commit()

        dir_abs = (BASE_DIR / a.storage_dir).resolve()
        dir_abs.mkdir(parents=True, exist_ok=True)
        (dir_abs / "report.json").write_text('{"canal_detected": true}')

    login_client(client, "jsonowner@clinic.org")
    res = client.get(f"/analysis/{target_id}/download/json")
    assert res.status_code == 200
    assert res.mimetype == "application/json"
    assert b"canal_detected" in res.data


def test_csv_download_works_for_owner(app, client):
    """13. CSV report download works for the authenticated analysis owner."""
    target_id = "h0000000000000000000000000000013"
    with app.app_context():
        user = User(name="Dr. CSV Owner", email="csvowner@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

        a = Analysis(
            id=target_id,
            user_id=user.id,
            original_filename="csv_scan.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(a)
        db.session.commit()

        dir_abs = (BASE_DIR / a.storage_dir).resolve()
        dir_abs.mkdir(parents=True, exist_ok=True)
        (dir_abs / "report.csv").write_text("metric,value\ncanal,1\n")

    login_client(client, "csvowner@clinic.org")
    res = client.get(f"/analysis/{target_id}/download/csv")
    assert res.status_code == 200
    assert "text/csv" in res.mimetype
    assert b"metric,value" in res.data


def test_other_user_cannot_download_reports(app):
    """14. User B cannot download User A's PDF, JSON, or CSV reports (returns 404)."""
    target_id = "h0000000000000000000000000000014"
    with app.app_context():
        user_a = User(name="User A", email="ua_rep@clinic.org", password="Password123!")
        user_b = User(name="User B", email="ub_rep@clinic.org", password="Password123!")
        db.session.add_all([user_a, user_b])
        db.session.commit()

        a = Analysis(
            id=target_id,
            user_id=user_a.id,
            original_filename="private.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(a)
        db.session.commit()

        dir_abs = (BASE_DIR / a.storage_dir).resolve()
        dir_abs.mkdir(parents=True, exist_ok=True)
        (dir_abs / "report.pdf").write_bytes(b"%PDF mock")
        (dir_abs / "report.json").write_text('{"secret": 1}')
        (dir_abs / "report.csv").write_text("secret,1")

    client_b = app.test_client()
    login_client(client_b, "ub_rep@clinic.org")

    assert client_b.get(f"/analysis/{target_id}/download/pdf").status_code == 404
    assert client_b.get(f"/analysis/{target_id}/download/json").status_code == 404
    assert client_b.get(f"/analysis/{target_id}/download/csv").status_code == 404


def test_existing_analysis_detail_authorization_still_works(app):
    """15. Existing analysis-detail authorization continues to return 404 to unauthorized users."""
    target_id = "h0000000000000000000000000000015"
    with app.app_context():
        user_a = User(name="User A", email="ua_detail_h@clinic.org", password="Password123!")
        user_b = User(name="User B", email="ub_detail_h@clinic.org", password="Password123!")
        db.session.add_all([user_a, user_b])
        db.session.commit()

        a = Analysis(
            id=target_id,
            user_id=user_a.id,
            original_filename="xray.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(a)
        db.session.commit()

    client_b = app.test_client()
    login_client(client_b, "ub_detail_h@clinic.org")

    res = client_b.get(f"/analysis/{target_id}")
    assert res.status_code == 404
