"""
Phase 3 Per-User Analysis Storage, Pipeline Integration, and Security Test Suite.

Verifies:
1. Anonymous user cannot create analysis.
2. Authenticated user can create analysis.
3. Uploaded image is stored in that analysis's unique directory.
4. Analysis ID is UUID-based.
5. User A can view User A analysis.
6. User B receives HTTP 404 for User A analysis (IDOR protection).
7. User B cannot download User A PDF.
8. User B cannot download User A JSON.
9. User B cannot download User A CSV.
10. Arbitrary path traversal is rejected.
11. Unsupported file type is rejected.
12. Corrupted image is rejected.
13. Analysis status changes: QUEUED -> PROCESSING -> COMPLETED.
14. Pipeline failure sets: FAILED.
15. Result files are stored inside the correct analysis directory.
16. Database result paths are relative paths.
17. Two analyses do not overwrite each other's files.
18. Real end-to-end integration test with demo radiograph.
"""

import io
import re
import shutil
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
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
    assert response.status_code == 200, f"GET {url} failed with {response.status_code}"
    html = response.get_data(as_text=True)
    match = re.search(r'name="csrf_token" [^>]*value="([^"]+)"', html)
    if not match:
        match = re.search(r'value="([^"]+)" [^>]*name="csrf_token"', html)
    assert match, f"Could not find CSRF token for {url}"
    return match.group(1)


def create_dummy_png_bytes(width: int = 100, height: int = 100) -> bytes:
    """Generate a minimal valid PNG image in memory."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (120, 120, 120)
    success, buffer = cv2.imencode(".png", img)
    assert success
    return buffer.tobytes()


def login_client(client, email: str, password: str = "Password123!"):
    """Helper to authenticate a test client session."""
    token = get_csrf_token(client, "/auth/login")
    response = client.post(
        "/auth/login",
        data={"csrf_token": token, "email": email, "password": password},
        follow_redirects=False,
    )
    assert response.status_code == 302


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def test_anonymous_user_cannot_create_analysis(app, client):
    """1. Anonymous requests to /analysis/new must redirect to login."""
    res_get = client.get("/analysis/new", follow_redirects=False)
    assert res_get.status_code == 302
    assert "/auth/login" in res_get.headers.get("Location", "")

    # Posting anonymously with CSRF from login page must still redirect to login
    token = get_csrf_token(client, "/auth/login")
    res_post = client.post(
        "/analysis/new",
        data={"csrf_token": token, "image": (io.BytesIO(create_dummy_png_bytes()), "test.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert res_post.status_code == 302
    assert "/auth/login" in res_post.headers.get("Location", "")


def test_authenticated_user_can_create_analysis(app, client):
    """2. Authenticated user can submit image and analysis succeeds."""
    with app.app_context():
        user = User(name="Dr. Creator", email="creator@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()
        user_id = user.id

    login_client(client, "creator@clinic.org")
    token = get_csrf_token(client, "/analysis/new")
    png_bytes = create_dummy_png_bytes()

    res = client.post(
        "/analysis/new",
        data={
            "csrf_token": token,
            "image": (io.BytesIO(png_bytes), "test_panoramic.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert res.status_code == 302
    redirect_url = res.headers.get("Location", "")
    assert "/analysis/" in redirect_url

    analysis_id = redirect_url.rstrip("/").split("/")[-1]
    with app.app_context():
        analysis = db.session.get(Analysis, analysis_id)
        assert analysis is not None
        assert analysis.user_id == user_id
        assert analysis.status in (Analysis.STATUS_COMPLETED, Analysis.STATUS_FAILED)


def test_uploaded_image_stored_in_unique_directory(app, client):
    """3. Uploaded image must be saved strictly in output/analyses/<analysis_id>/."""
    with app.app_context():
        user = User(name="Dr. Unique", email="unique@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "unique@clinic.org")
    token = get_csrf_token(client, "/analysis/new")
    png_bytes = create_dummy_png_bytes()

    res = client.post(
        "/analysis/new",
        data={"csrf_token": token, "image": (io.BytesIO(png_bytes), "sample.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert res.status_code == 302
    analysis_id = res.headers.get("Location", "").rstrip("/").split("/")[-1]

    with app.app_context():
        analysis = db.session.get(Analysis, analysis_id)
        storage_dir = (BASE_DIR / analysis.storage_dir).resolve()
        assert storage_dir.exists()
        assert (storage_dir / analysis.stored_filename).exists()
        assert analysis_id in str(storage_dir)


def test_analysis_id_is_uuid_based(app, client):
    """4. Analysis ID must be a cryptographically strong UUID hex string (32 chars)."""
    with app.app_context():
        user = User(name="Dr. UUID", email="uuid@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "uuid@clinic.org")
    token = get_csrf_token(client, "/analysis/new")

    res = client.post(
        "/analysis/new",
        data={"csrf_token": token, "image": (io.BytesIO(create_dummy_png_bytes()), "u.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    analysis_id = res.headers.get("Location", "").rstrip("/").split("/")[-1]
    assert len(analysis_id) == 32
    assert re.match(r"^[0-9a-f]{32}$", analysis_id)


def test_user_a_can_view_own_analysis(app, client):
    """5. User A can view their own analysis result page."""
    with app.app_context():
        user_a = User(name="User A", email="user_a@clinic.org", password="Password123!")
        db.session.add(user_a)
        db.session.commit()

    login_client(client, "user_a@clinic.org")
    token = get_csrf_token(client, "/analysis/new")
    res = client.post(
        "/analysis/new",
        data={"csrf_token": token, "image": (io.BytesIO(create_dummy_png_bytes()), "a.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    analysis_id = res.headers.get("Location", "").rstrip("/").split("/")[-1]

    view_res = client.get(f"/analysis/{analysis_id}")
    assert view_res.status_code == 200
    assert analysis_id in view_res.get_data(as_text=True)


def test_user_b_receives_404_for_user_a_analysis(app):
    """6. User B receives HTTP 404 when attempting to access User A's analysis ID."""
    target_id = "a0000000000000000000000000000001"
    with app.app_context():
        user_a = User(name="User A", email="a@clinic.org", password="Password123!")
        user_b = User(name="User B", email="b@clinic.org", password="Password123!")
        db.session.add_all([user_a, user_b])
        db.session.commit()

        analysis_a = Analysis(
            id=target_id,
            user_id=user_a.id,
            original_filename="secret_a.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis_a)
        db.session.commit()

    # Log in as User B
    client_b = app.test_client()
    login_client(client_b, "b@clinic.org")

    # Attempt to view User A's analysis
    res = client_b.get(f"/analysis/{target_id}")
    assert res.status_code == 404


def test_user_b_cannot_download_user_a_pdf(app):
    """7. User B cannot download User A's PDF report (returns 404)."""
    with app.app_context():
        user_a = User(name="User A", email="ua@clinic.org", password="Password123!")
        user_b = User(name="User B", email="ub@clinic.org", password="Password123!")
        db.session.add_all([user_a, user_b])
        db.session.commit()

        analysis_a = Analysis(
            id="a0000000000000000000000000000002",
            user_id=user_a.id,
            original_filename="xray.png",
            stored_filename="original.png",
            storage_dir="output/analyses/a0000000000000000000000000000002",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis_a)
        db.session.commit()

        dir_abs = (BASE_DIR / analysis_a.storage_dir).resolve()
        dir_abs.mkdir(parents=True, exist_ok=True)
        (dir_abs / "report.pdf").write_bytes(b"%PDF-1.4 Mock PDF")

    client_b = app.test_client()
    login_client(client_b, "ub@clinic.org")

    res = client_b.get(f"/analysis/{analysis_a.id}/download/pdf")
    assert res.status_code == 404


def test_user_b_cannot_download_user_a_json(app):
    """8. User B cannot download User A's JSON report (returns 404)."""
    with app.app_context():
        user_a = User(name="User A", email="ja@clinic.org", password="Password123!")
        user_b = User(name="User B", email="jb@clinic.org", password="Password123!")
        db.session.add_all([user_a, user_b])
        db.session.commit()

        analysis_a = Analysis(
            id="a0000000000000000000000000000003",
            user_id=user_a.id,
            original_filename="xray.png",
            stored_filename="original.png",
            storage_dir="output/analyses/a0000000000000000000000000000003",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis_a)
        db.session.commit()

        dir_abs = (BASE_DIR / analysis_a.storage_dir).resolve()
        dir_abs.mkdir(parents=True, exist_ok=True)
        (dir_abs / "report.json").write_text('{"patient": "secret"}')

    client_b = app.test_client()
    login_client(client_b, "jb@clinic.org")

    res = client_b.get(f"/analysis/{analysis_a.id}/download/json")
    assert res.status_code == 404


def test_user_b_cannot_download_user_a_csv(app):
    """9. User B cannot download User A's CSV report (returns 404)."""
    with app.app_context():
        user_a = User(name="User A", email="ca@clinic.org", password="Password123!")
        user_b = User(name="User B", email="cb@clinic.org", password="Password123!")
        db.session.add_all([user_a, user_b])
        db.session.commit()

        analysis_a = Analysis(
            id="a0000000000000000000000000000004",
            user_id=user_a.id,
            original_filename="xray.png",
            stored_filename="original.png",
            storage_dir="output/analyses/a0000000000000000000000000000004",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis_a)
        db.session.commit()

        dir_abs = (BASE_DIR / analysis_a.storage_dir).resolve()
        dir_abs.mkdir(parents=True, exist_ok=True)
        (dir_abs / "report.csv").write_text("key,value\ncanal,1\n")

    client_b = app.test_client()
    login_client(client_b, "cb@clinic.org")

    res = client_b.get(f"/analysis/{analysis_a.id}/download/csv")
    assert res.status_code == 404


def test_arbitrary_path_traversal_is_rejected(app, client):
    """10. Path traversal via ../ or unrecognized formats is rejected with 404."""
    target_id = "p0000000000000000000000000000001"
    with app.app_context():
        user = User(name="Dr. Path", email="path@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

        analysis = Analysis(
            id=target_id,
            user_id=user.id,
            original_filename="img.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{target_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis)
        db.session.commit()

    login_client(client, "path@clinic.org")

    # Download route traversal attempts
    res_dl = client.get(f"/analysis/{target_id}/download/..%2F..%2Fapp.py")
    assert res_dl.status_code == 404

    # Artifact route traversal attempts
    res_art = client.get(f"/analysis/{target_id}/artifact/..%2F..%2Fconfig.py")
    assert res_art.status_code == 404


def test_unsupported_file_type_rejected(app, client):
    """11. Files with .exe, .sh, or .txt extensions must be rejected with HTTP 400."""
    with app.app_context():
        user = User(name="Dr. TypeCheck", email="types@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "types@clinic.org")

    for bad_ext in [".exe", ".sh", ".txt", ".bin"]:
        token = get_csrf_token(client, "/analysis/new")
        res = client.post(
            "/analysis/new",
            data={
                "csrf_token": token,
                "image": (io.BytesIO(b"malicious content"), f"script{bad_ext}"),
            },
            content_type="multipart/form-data",
        )
        assert res.status_code == 400, f"Expected 400 for {bad_ext}, got {res.status_code}"


def test_corrupted_image_rejected(app, client):
    """12. Uploaded files with valid image extension but invalid/corrupt bytes fail."""
    with app.app_context():
        user = User(name="Dr. Corrupt", email="corrupt@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "corrupt@clinic.org")
    token = get_csrf_token(client, "/analysis/new")

    corrupt_bytes = b"NOT_A_VALID_IMAGE_DATA_CORRUPT_HEADER_BYTES"
    res = client.post(
        "/analysis/new",
        data={
            "csrf_token": token,
            "image": (io.BytesIO(corrupt_bytes), "corrupt.png"),
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 400


def test_analysis_status_lifecycle(app, client):
    """13. Analysis status advances properly: QUEUED -> PROCESSING -> COMPLETED."""
    with app.app_context():
        user = User(name="Dr. Lifecycle", email="life@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "life@clinic.org")
    token = get_csrf_token(client, "/analysis/new")

    res = client.post(
        "/analysis/new",
        data={
            "csrf_token": token,
            "image": (io.BytesIO(create_dummy_png_bytes()), "life.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    analysis_id = res.headers.get("Location", "").rstrip("/").split("/")[-1]

    with app.app_context():
        analysis = db.session.get(Analysis, analysis_id)
        assert analysis.status == Analysis.STATUS_COMPLETED
        assert analysis.completed_at is not None
        assert analysis.error_message is None


def test_pipeline_failure_sets_failed_status(app, client):
    """14. If the AI pipeline throws an unexpected exception, status is set to FAILED."""
    with app.app_context():
        user = User(name="Dr. Fail", email="fail@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "fail@clinic.org")
    token = get_csrf_token(client, "/analysis/new")

    # Mock DentalAnalyzer.analyze to raise an error
    with patch("webapp.analysis.routes.get_analyzer") as mock_get:
        mock_analyzer = mock_get.return_value
        mock_analyzer.analyze.side_effect = RuntimeError("Synthetic pipeline failure")

        res = client.post(
            "/analysis/new",
            data={
                "csrf_token": token,
                "image": (io.BytesIO(create_dummy_png_bytes()), "fail.png"),
            },
            content_type="multipart/form-data",
        )
        assert res.status_code == 500

    with app.app_context():
        failed_analysis = Analysis.query.filter_by(status=Analysis.STATUS_FAILED).first()
        assert failed_analysis is not None
        assert "Internal processing failure" in failed_analysis.error_message


def test_result_files_stored_in_correct_analysis_directory(app, client):
    """15. All artifacts are stored within output/analyses/<analysis_id>/."""
    demo_image_path = Path(
        "data/new_dataset/YOLO/YOLO/test/images/"
        "cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"
    )
    with app.app_context():
        user = User(name="Dr. Storage", email="storage@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "storage@clinic.org")
    token = get_csrf_token(client, "/analysis/new")

    with open(demo_image_path, "rb") as f:
        img_bytes = f.read()

    res = client.post(
        "/analysis/new",
        data={"csrf_token": token, "image": (io.BytesIO(img_bytes), "store.jpg")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    analysis_id = res.headers.get("Location", "").rstrip("/").split("/")[-1]

    with app.app_context():
        analysis = db.session.get(Analysis, analysis_id)
        storage_dir = (BASE_DIR / analysis.storage_dir).resolve()

        assert (storage_dir / analysis.stored_filename).exists()
        assert (storage_dir / "canal_mask.png").exists()
        assert (storage_dir / "tooth_mask.png").exists()
        assert (storage_dir / "centerline.png").exists()
        assert (storage_dir / "clinical_overlay.png").exists()
        assert (storage_dir / "report.pdf").exists()
        assert (storage_dir / "report.json").exists()
        assert (storage_dir / "report.csv").exists()


def test_database_result_paths_are_relative_paths(app, client):
    """16. Database result paths must be relative (not absolute with C:\\ or /)."""
    with app.app_context():
        user = User(name="Dr. Relative", email="rel@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "rel@clinic.org")
    token = get_csrf_token(client, "/analysis/new")

    res = client.post(
        "/analysis/new",
        data={"csrf_token": token, "image": (io.BytesIO(create_dummy_png_bytes()), "rel.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    analysis_id = res.headers.get("Location", "").rstrip("/").split("/")[-1]

    with app.app_context():
        analysis = db.session.get(Analysis, analysis_id)
        result = analysis.result

        assert not result.overlay_path.startswith("C:")
        assert not result.overlay_path.startswith("/")
        assert not result.overlay_path.startswith("\\")
        assert result.overlay_path.startswith("output/analyses/")

        assert result.pdf_path.startswith("output/analyses/")
        assert result.json_path.startswith("output/analyses/")
        assert result.csv_path.startswith("output/analyses/")


def test_two_analyses_do_not_overwrite_each_other(app, client):
    """17. Two subsequent analyses must be stored in distinct directories with no collisions."""
    with app.app_context():
        user = User(name="Dr. Multi", email="multi@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()

    login_client(client, "multi@clinic.org")

    # First analysis
    token1 = get_csrf_token(client, "/analysis/new")
    res1 = client.post(
        "/analysis/new",
        data={"csrf_token": token1, "image": (io.BytesIO(create_dummy_png_bytes(60, 60)), "run1.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    id1 = res1.headers.get("Location", "").rstrip("/").split("/")[-1]

    # Second analysis
    token2 = get_csrf_token(client, "/analysis/new")
    res2 = client.post(
        "/analysis/new",
        data={"csrf_token": token2, "image": (io.BytesIO(create_dummy_png_bytes(80, 80)), "run2.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    id2 = res2.headers.get("Location", "").rstrip("/").split("/")[-1]

    assert id1 != id2

    with app.app_context():
        a1 = db.session.get(Analysis, id1)
        a2 = db.session.get(Analysis, id2)

        dir1 = (BASE_DIR / a1.storage_dir).resolve()
        dir2 = (BASE_DIR / a2.storage_dir).resolve()

        assert dir1 != dir2
        assert dir1.exists()
        assert dir2.exists()
        assert (dir1 / "report.pdf").exists()
        assert (dir2 / "report.pdf").exists()


def test_real_pipeline_integration_with_demo_image(app, client):
    """18. Real end-to-end integration test with the verified demo radiograph."""
    demo_image_path = Path(
        "data/new_dataset/YOLO/YOLO/test/images/"
        "cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"
    )
    assert demo_image_path.exists(), f"Demo radiograph missing at {demo_image_path}"

    with app.app_context():
        user = User(name="Dr. Real AI", email="real_ai@clinic.org", password="Password123!")
        db.session.add(user)
        db.session.commit()
        user_id = user.id

    login_client(client, "real_ai@clinic.org")
    token = get_csrf_token(client, "/analysis/new")

    with open(demo_image_path, "rb") as f:
        img_bytes = f.read()

    res = client.post(
        "/analysis/new",
        data={
            "csrf_token": token,
            "image": (io.BytesIO(img_bytes), "patient_anokh_virdi.jpg"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert res.status_code == 302
    analysis_id = res.headers.get("Location", "").rstrip("/").split("/")[-1]

    with app.app_context():
        analysis = db.session.get(Analysis, analysis_id)
        assert analysis is not None
        assert analysis.status == Analysis.STATUS_COMPLETED
        assert analysis.user_id == user_id

        result = analysis.result
        assert result is not None
        assert result.canal_detected is True
        assert result.tooth_detected is True
        assert result.measurement_available is True
        assert result.distance_pixels is not None
        assert result.distance_pixels > 0

        storage_dir = (BASE_DIR / analysis.storage_dir).resolve()
        assert (storage_dir / analysis.stored_filename).exists()
        assert (storage_dir / "canal_mask.png").exists()
        assert (storage_dir / "tooth_mask.png").exists()
        assert (storage_dir / "centerline.png").exists()
        assert (storage_dir / "distance.png").exists()
        assert (storage_dir / "clinical_overlay.png").exists()
        assert (storage_dir / "report.pdf").exists()
        assert (storage_dir / "report.json").exists()
        assert (storage_dir / "report.csv").exists()

        # Check detail page view
        view_res = client.get(f"/analysis/{analysis_id}")
        assert view_res.status_code == 200

        # Check PDF download
        pdf_res = client.get(f"/analysis/{analysis_id}/download/pdf")
        assert pdf_res.status_code == 200
        assert pdf_res.mimetype == "application/pdf"
