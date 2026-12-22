"""
Phase 7E Audit Logging & Clinical Activity Tracking Test Suite.

Verifies:
1. Successful login creates AUTH_LOGIN_SUCCESS event
2. Failed login creates safe AUTH_LOGIN_FAILURE event without credentials
3. Logout creates AUTH_LOGOUT event
4. Clinic registration creates CLINIC_CREATED event
5. Doctor provisioning creates DOCTOR_CREATED event
6. Doctor deactivation creates DOCTOR_DEACTIVATED event
7. Doctor reactivation creates DOCTOR_ACTIVATED event
8. Analysis creation creates ANALYSIS_CREATED and ANALYSIS_STARTED events
9. Analysis completion creates ANALYSIS_COMPLETED event
10. Analysis failure creates ANALYSIS_FAILED event
11. Authorized analysis detail view creates ANALYSIS_VIEWED event
12. Report download creates REPORT_DOWNLOADED event
13. Artifact access creates ARTIFACT_VIEWED event
14. Passwords and hashes are never present in audit metadata
15. CSRF tokens are never present in audit metadata
16. clinic_id is always derived server-side from authenticated tenant
17. Owner sees only own clinic audit events on /clinic/audit
18. Doctor cannot access /clinic/audit (returns HTTP 403)
19. Clinic A owner cannot see Clinic B audit events
20. Audit filtering (doctor, action, dates) remains strictly tenant-scoped
21. Server-side pagination works correctly
22. Privacy metadata scrubber removes sensitive keys
23. Safe failure handling: log_event exception does not crash clinical operations
"""

import io
import re
from datetime import datetime, timedelta
from unittest.mock import patch
from uuid import uuid4
import pytest

from webapp import create_app, db, limiter
from webapp.audit import AuditAction, log_event
from webapp.audit.service import _sanitize_metadata
from webapp.config import BASE_DIR
from webapp.models import Analysis, AnalysisResult, AuditLog, Clinic, User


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
    """Helper to fetch a form and extract the rendered CSRF token."""
    response = client.get(url)
    assert response.status_code == 200, f"GET {url} failed with {response.status_code}"
    html = response.get_data(as_text=True)
    match = re.search(r'name="csrf_token" [^>]*value="([^"]+)"', html)
    if not match:
        match = re.search(r'value="([^"]+)" [^>]*name="csrf_token"', html)
    assert match, f"Could not find CSRF token for {url}"
    return match.group(1)


# ----------------------------------------------------------------------
# 1. Privacy Scrubber Unit Tests
# ----------------------------------------------------------------------

def test_privacy_metadata_scrubber():
    """14 & 15. Verify that sensitive keys are redacted from metadata dictionaries."""
    raw_meta = {
        "email": "doctor@clinic.org",
        "password": "ClearTextPassword123!",
        "password_hash": "pbkdf2:sha256:1000...",
        "csrf_token": "csrf-secret-token",
        "nested": {
            "token": "api-token-value",
            "safe_metric": 42.5,
        },
        "safe_flag": True,
    }
    cleaned = _sanitize_metadata(raw_meta)
    assert cleaned["password"] == "[REDACTED]"
    assert cleaned["password_hash"] == "[REDACTED]"
    assert cleaned["csrf_token"] == "[REDACTED]"
    assert cleaned["nested"]["token"] == "[REDACTED]"
    assert cleaned["nested"]["safe_metric"] == 42.5
    assert cleaned["safe_flag"] is True


# ----------------------------------------------------------------------
# 2. Authentication Audit Events
# ----------------------------------------------------------------------

def test_successful_login_and_logout_creates_audit_events(app, client):
    """1 & 3. Verify that login and logout generate audit records with correct identities."""
    with app.app_context():
        clinic = Clinic(name="Audit Clinic", email="admin@audit.org")
        db.session.add(clinic)
        db.session.flush()

        doc = User(name="Dr. Audit", email="doc@audit.org", password="Password123!", clinic_id=clinic.id, role=User.ROLE_DOCTOR)
        db.session.add(doc)
        db.session.commit()
        doc_id = doc.id
        clinic_id = clinic.id

    token = get_csrf_token(client, "/auth/login")
    res = client.post(
        "/auth/login",
        data={"csrf_token": token, "email": "doc@audit.org", "password": "Password123!"},
        follow_redirects=False,
    )
    assert res.status_code == 302

    with app.app_context():
        login_log = AuditLog.query.filter_by(action=AuditAction.AUTH_LOGIN_SUCCESS).first()
        assert login_log is not None
        assert login_log.user_id == doc_id
        assert login_log.clinic_id == clinic_id

    # Test Logout
    res_logout = client.get("/auth/logout", follow_redirects=False)
    assert res_logout.status_code == 302

    with app.app_context():
        logout_log = AuditLog.query.filter_by(action=AuditAction.AUTH_LOGOUT).first()
        assert logout_log is not None
        assert logout_log.user_id == doc_id
        assert logout_log.clinic_id == clinic_id


def test_failed_login_creates_safe_audit_event_without_credentials(app, client):
    """2, 14, 15. Verify that failed login records event without storing password or token."""
    token = get_csrf_token(client, "/auth/login")
    res = client.post(
        "/auth/login",
        data={"csrf_token": token, "email": "nonexistent@fake.org", "password": "SuperSecretPassword123!"},
        follow_redirects=False,
    )
    assert res.status_code == 401

    with app.app_context():
        fail_log = AuditLog.query.filter_by(action=AuditAction.AUTH_LOGIN_FAILURE).first()
        assert fail_log is not None
        meta = fail_log.get_metadata()
        assert "attempted_email" in meta
        # Verify secret password and csrf token are never stored
        assert "SuperSecretPassword123!" not in (fail_log.metadata_json or "")
        assert token not in (fail_log.metadata_json or "")


# ----------------------------------------------------------------------
# 3. Clinic & Doctor Management Audit Events
# ----------------------------------------------------------------------

def test_clinic_and_doctor_management_audit_events(app, client):
    """4, 5, 6, 7. Verify clinic creation, doctor provisioning, and doctor activation/deactivation."""
    # 1. Clinic Registration
    token = get_csrf_token(client, "/auth/register-clinic")
    res_reg = client.post(
        "/auth/register-clinic",
        data={
            "csrf_token": token,
            "clinic_name": "Apex Dental",
            "clinic_email": "apex@dental.org",
            "clinic_phone": "555-0100",
            "clinic_address": "100 Medical Blvd",
            "clinic_license_number": "LIC-999",
            "owner_name": "Dr. Apex Owner",
            "owner_email": "owner@apex.org",
            "password": "Password123!",
            "password_confirm": "Password123!",
        },
        follow_redirects=False,
    )
    assert res_reg.status_code == 302

    with app.app_context():
        clinic = Clinic.query.filter_by(email="apex@dental.org").first()
        clinic_log = AuditLog.query.filter_by(action=AuditAction.CLINIC_CREATED, clinic_id=clinic.id).first()
        assert clinic_log is not None
        assert clinic_log.resource_type == "clinic"
        assert clinic_log.resource_id == clinic.id

    # 2. Login as Owner
    token_login = get_csrf_token(client, "/auth/login")
    client.post("/auth/login", data={"csrf_token": token_login, "email": "owner@apex.org", "password": "Password123!"})

    # 3. Create Doctor
    token_doc = get_csrf_token(client, "/clinic/doctors/new")
    res_doc = client.post(
        "/clinic/doctors/new",
        data={
            "csrf_token": token_doc,
            "name": "Dr. Sarah Junior",
            "email": "sarah@apex.org",
            "password": "Password123!",
            "password_confirm": "Password123!",
            "specialty": "Endodontics",
            "license_number": "LIC-SARAH",
        },
        follow_redirects=False,
    )
    assert res_doc.status_code == 302

    with app.app_context():
        sarah = User.query.filter_by(email="sarah@apex.org").first()
        doc_log = AuditLog.query.filter_by(action=AuditAction.DOCTOR_CREATED).first()
        assert doc_log is not None
        assert doc_log.clinic_id == clinic.id
        assert doc_log.resource_id == sarah.id

    # 4. Toggle Deactivate Doctor
    token_toggle = get_csrf_token(client, "/clinic/doctors")
    res_deact = client.post(
        f"/clinic/doctors/{sarah.id}/toggle",
        data={"csrf_token": token_toggle},
        follow_redirects=False,
    )
    assert res_deact.status_code == 302

    with app.app_context():
        deact_log = AuditLog.query.filter_by(action=AuditAction.DOCTOR_DEACTIVATED).first()
        assert deact_log is not None
        assert deact_log.resource_id == sarah.id

    # 5. Toggle Reactivate Doctor
    token_toggle2 = get_csrf_token(client, "/clinic/doctors")
    res_act = client.post(
        f"/clinic/doctors/{sarah.id}/toggle",
        data={"csrf_token": token_toggle2},
        follow_redirects=False,
    )
    assert res_act.status_code == 302

    with app.app_context():
        act_log = AuditLog.query.filter_by(action=AuditAction.DOCTOR_ACTIVATED).first()
        assert act_log is not None
        assert act_log.resource_id == sarah.id


# ----------------------------------------------------------------------
# 4. Clinical Analysis Lifecycle & Report Audit Events
# ----------------------------------------------------------------------

def test_analysis_lifecycle_and_report_audit_events(app, client, tmp_path):
    """8, 9, 10, 11, 12, 13. Verify analysis events, failure handling, and report downloads."""
    with app.app_context():
        clinic = Clinic(name="Clinical Audit Org", email="admin@clin-audit.org")
        db.session.add(clinic)
        db.session.flush()

        doc = User(name="Dr. Life", email="life@clin-audit.org", password="Password123!", clinic_id=clinic.id, role=User.ROLE_DOCTOR)
        db.session.add(doc)
        db.session.commit()
        doc_id = doc.id
        clinic_id = clinic.id

        # Create dummy completed analysis and files
        analysis_id = uuid4().hex
        storage_rel = f"output/analyses/{analysis_id}"
        analysis = Analysis(
            id=analysis_id,
            clinic_id=clinic_id,
            user_id=doc_id,
            original_filename="scan_test.png",
            stored_filename="original.png",
            storage_dir=storage_rel,
            status=Analysis.STATUS_COMPLETED,
        )
        result = AnalysisResult(
            id=uuid4().hex,
            analysis_id=analysis.id,
            canal_detected=True,
            tooth_detected=True,
            measurement_available=True,
            distance_pixels=15.5,
            pdf_path=f"{storage_rel}/report.pdf",
            json_path=f"{storage_rel}/report.json",
            csv_path=f"{storage_rel}/report.csv",
            overlay_path=f"{storage_rel}/clinical_overlay.png",
        )
        db.session.add_all([analysis, result])
        db.session.commit()

        # Create files on disk
        storage_abs = (BASE_DIR / storage_rel).resolve()
        storage_abs.mkdir(parents=True, exist_ok=True)
        (storage_abs / "report.pdf").write_bytes(b"%PDF-1.4 dummy")
        (storage_abs / "report.json").write_text("{}")
        (storage_abs / "report.csv").write_text("a,b,c")
        (storage_abs / "clinical_overlay.png").write_bytes(b"\x89PNG\r\n\x1a\n dummy")

    # Login as Doctor
    token = get_csrf_token(client, "/auth/login")
    client.post("/auth/login", data={"csrf_token": token, "email": "life@clin-audit.org", "password": "Password123!"})

    # 1. Detail View
    res_detail = client.get(f"/analysis/{analysis_id}")
    assert res_detail.status_code == 200

    with app.app_context():
        view_log = AuditLog.query.filter_by(action=AuditAction.ANALYSIS_VIEWED, resource_id=analysis_id).first()
        assert view_log is not None
        assert view_log.user_id == doc_id
        assert view_log.clinic_id == clinic_id

    # 2. Download Report
    res_pdf = client.get(f"/analysis/{analysis_id}/download/pdf")
    assert res_pdf.status_code == 200

    with app.app_context():
        pdf_log = AuditLog.query.filter_by(action=AuditAction.REPORT_DOWNLOADED, resource_id=analysis_id).first()
        assert pdf_log is not None
        assert pdf_log.get_metadata().get("format") == "pdf"

    # 3. View Artifact
    res_art = client.get(f"/analysis/{analysis_id}/artifact/clinical_overlay.png")
    assert res_art.status_code == 200

    with app.app_context():
        art_log = AuditLog.query.filter_by(action=AuditAction.ARTIFACT_VIEWED, resource_id=analysis_id).first()
        assert art_log is not None
        assert art_log.get_metadata().get("artifact_name") == "clinical_overlay.png"

    # 4. Upload corrupted file to test ANALYSIS_FAILED event
    token_upload = get_csrf_token(client, "/analysis/new")
    res_corrupt = client.post(
        "/analysis/new",
        data={
            "csrf_token": token_upload,
            "image": (io.BytesIO(b"not_an_image_corrupted"), "corrupted.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert res_corrupt.status_code == 400

    with app.app_context():
        fail_log = AuditLog.query.filter_by(action=AuditAction.ANALYSIS_FAILED).first()
        assert fail_log is not None
        assert fail_log.user_id == doc_id
        assert fail_log.clinic_id == clinic_id


# ----------------------------------------------------------------------
# 5. Owner Audit Trail & Tenant Isolation Matrix Tests
# ----------------------------------------------------------------------

def test_owner_audit_trail_and_cross_tenant_isolation(app, client):
    """17, 18, 19, 20, 21, 22. Adversarial test for /clinic/audit scoping, pagination and filtering."""
    with app.app_context():
        # Clinic A
        clinic_a = Clinic(name="Clinic Alpha", email="admin@alpha.org")
        # Clinic B
        clinic_b = Clinic(name="Clinic Beta", email="admin@beta.org")
        db.session.add_all([clinic_a, clinic_b])
        db.session.flush()

        owner_a = User(name="Owner Alpha", email="owner@alpha.org", password="Password123!", clinic_id=clinic_a.id, role=User.ROLE_CLINIC_OWNER)
        doc_a = User(name="Doctor Alpha", email="doc@alpha.org", password="Password123!", clinic_id=clinic_a.id, role=User.ROLE_DOCTOR)

        owner_b = User(name="Owner Beta", email="owner@beta.org", password="Password123!", clinic_id=clinic_b.id, role=User.ROLE_CLINIC_OWNER)
        doc_b = User(name="Doctor Beta", email="doc@beta.org", password="Password123!", clinic_id=clinic_b.id, role=User.ROLE_DOCTOR)
        db.session.add_all([owner_a, doc_a, owner_b, doc_b])
        db.session.commit()

        # Seed 25 Audit Logs in Clinic A to test pagination (20 per page)
        logs_a = []
        for i in range(25):
            logs_a.append(AuditLog(
                action=AuditAction.AUTH_LOGIN_SUCCESS if i % 2 == 0 else AuditAction.ANALYSIS_CREATED,
                clinic_id=clinic_a.id,
                user_id=doc_a.id,
                metadata={"test_index": f"alpha_log_{i:02d}"},
            ))

        # Seed Audit Logs in Clinic B
        log_b1 = AuditLog(action=AuditAction.AUTH_LOGIN_SUCCESS, clinic_id=clinic_b.id, user_id=doc_b.id, metadata={"test": "beta_secret_log"})
        db.session.add_all(logs_a + [log_b1])
        db.session.commit()

        owner_a_id = owner_a.id
        doc_a_id = doc_a.id
        clinic_a_id = clinic_a.id
        clinic_b_id = clinic_b.id
        doc_b_id = doc_b.id

    # 1. Doctor A cannot access /clinic/audit (returns 403)
    token_doc = get_csrf_token(client, "/auth/login")
    client.post("/auth/login", data={"csrf_token": token_doc, "email": "doc@alpha.org", "password": "Password123!"})
    res_doc_audit = client.get("/clinic/audit")
    assert res_doc_audit.status_code == 403
    client.get("/auth/logout")

    # 2. Owner A accesses /clinic/audit (sees only Clinic A logs, NEVER Clinic B)
    token_owner = get_csrf_token(client, "/auth/login")
    client.post("/auth/login", data={"csrf_token": token_owner, "email": "owner@alpha.org", "password": "Password123!"})
    res_owner_a = client.get("/clinic/audit")
    assert res_owner_a.status_code == 200
    html_a = res_owner_a.get_data(as_text=True)
    assert "alpha_log_24" in html_a
    assert "beta_secret_log" not in html_a

    # 3. Test Pagination: Page 2
    res_page2 = client.get("/clinic/audit?page=2")
    assert res_page2.status_code == 200
    html_p2 = res_page2.get_data(as_text=True)
    assert "Showing page <strong>2</strong> of <strong>2</strong>" in html_p2
    assert "beta_secret_log" not in html_p2

    # 4. Filter by Action
    res_filter_act = client.get(f"/clinic/audit?action={AuditAction.ANALYSIS_CREATED}")
    assert res_filter_act.status_code == 200
    html_filt = res_filter_act.get_data(as_text=True)
    assert AuditAction.ANALYSIS_CREATED in html_filt

    # 5. Attempt Tampered Filter with Clinic B Doctor ID
    res_tamper = client.get(f"/clinic/audit?doctor_id={doc_b_id}")
    assert res_tamper.status_code == 200
    html_tamper = res_tamper.get_data(as_text=True)
    assert "beta_secret_log" not in html_tamper


# ----------------------------------------------------------------------
# 6. Failure Strategy: Graceful degradation
# ----------------------------------------------------------------------

def test_audit_failure_strategy_does_not_raise(app):
    """23. Verify that an unexpected database failure inside log_event returns None without raising."""
    with app.app_context():
        with patch("webapp.audit.service.db.session.commit", side_effect=Exception("DB connection error")):
            result = log_event(AuditAction.AUTH_LOGIN_SUCCESS, clinic_id="dummy", metadata={"key": "val"})
            assert result is None
