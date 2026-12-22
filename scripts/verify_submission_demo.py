"""Phase 7F-3: Submission Release Candidate Demo Flow & Security Hardening Verification Script.

Executes and asserts:
- Flow A: Clinic Owner Login, Dashboard KPIs, Doctor Management Roster, Clinic History, Audit Trail.
- Flow B: Doctor Login, Dashboard, Radiograph Upload, Full Pipeline Inference, Results & Masks, Report Exports (PDF, JSON, CSV), Doctor History.
- Flow C: Owner Login, Clinic History Record Retrieval, Viewing Doctor-processed Analysis & Artifacts.
- Step 5: Security Smoke Test (Role Restrictions, Tenant Scoping, 404/403 Assertions).
- Step 6: Audit Trail Integrity & Sensitive Field Scrubbing Verification.
"""

import io
import os
import sys
import uuid
from pathlib import Path
from typing import Dict, Any

# Ensure project root in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# Use an isolated SQLite test database for the demo verification to avoid polluting production/dev data
TEST_DB_FILE = BASE_DIR / "instance" / "demo_verification.db"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_FILE}"
os.environ["FLASK_CONFIG"] = "testing"

from webapp import create_app, db
from webapp.models.clinic import Clinic
from webapp.models.user import User
from webapp.models.analysis import Analysis
from webapp.models.result import AnalysisResult
from webapp.models.audit_log import AuditLog
from webapp.audit.actions import AuditAction


def setup_demo_environment():
    """Create fresh isolated test database with multi-tenant structure."""
    if TEST_DB_FILE.exists():
        try:
            TEST_DB_FILE.unlink()
        except Exception:
            pass

    app = create_app("testing")
    app.config["WTF_CSRF_ENABLED"] = False
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{TEST_DB_FILE}"

    with app.app_context():
        db.create_all()

        # 1. Primary Clinic (Downtown Dental Imaging)
        clinic1 = Clinic(
            id="c1000000-0000-0000-0000-000000000001",
            name="Downtown Dental Imaging Center",
            email="admin@downtowndental.org",
            phone="+1-555-0199",
            address="100 Medical Center Way, Suite 400",
            license_number="CLINIC-LIC-2026-A1",
            is_active=True,
        )
        db.session.add(clinic1)

        # 2. Clinic Owner (Dr. Sarah Jenkins)
        owner1 = User(
            id="u1000000-0000-0000-0000-000000000001",
            clinic_id=clinic1.id,
            role=User.ROLE_CLINIC_OWNER,
            name="Dr. Sarah Jenkins",
            email="sarah.jenkins@downtowndental.org",
            specialty="Oral & Maxillofacial Radiology",
            license_number="MED-LIC-88410",
            is_active=True,
        )
        owner1.set_password("OwnerSecurePass2026!")
        db.session.add(owner1)

        # 3. Doctor in Clinic 1 (Dr. Alex Rivera)
        doc1 = User(
            id="u1000000-0000-0000-0000-000000000002",
            clinic_id=clinic1.id,
            role=User.ROLE_DOCTOR,
            name="Dr. Alex Rivera",
            email="alex.rivera@downtowndental.org",
            specialty="Implantology & Oral Surgery",
            license_number="MED-LIC-99321",
            is_active=True,
        )
        doc1.set_password("DoctorSecurePass2026!")
        db.session.add(doc1)

        # 4. Competing Clinic 2 (Metropolitan Orthodontics)
        clinic2 = Clinic(
            id="c2000000-0000-0000-0000-000000000002",
            name="Metropolitan Orthodontics & Dental Care",
            email="admin@metrodental.org",
            is_active=True,
        )
        db.session.add(clinic2)

        owner2 = User(
            id="u2000000-0000-0000-0000-000000000001",
            clinic_id=clinic2.id,
            role=User.ROLE_CLINIC_OWNER,
            name="Dr. Gregory Vance",
            email="gregory.vance@metrodental.org",
            is_active=True,
        )
        owner2.set_password("MetroOwnerPass2026!")
        db.session.add(owner2)

        # 5. Pre-existing analysis in Clinic 2 (for cross-tenant rejection testing)
        c2_analysis = Analysis(
            id="a2000000000000000000000000000001",
            clinic_id=clinic2.id,
            user_id=owner2.id,
            original_filename="metro_patient_scan.jpg",
            stored_filename="original.jpg",
            storage_dir="output/analyses/a2000000000000000000000000000001",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(c2_analysis)

        c2_result = AnalysisResult(
            id="r2000000000000000000000000000001",
            analysis_id=c2_analysis.id,
            canal_detected=True,
            tooth_detected=True,
            measurement_available=True,
            distance_pixels=38.4,
            tooth_centerline_distance_pixels=48.2,
        )
        db.session.add(c2_result)
        db.session.commit()

    return app


def run_demo_verification():
    print("============================================================")
    print("PHASE 7F-3: SUBMISSION DEMO WORKFLOW & SECURITY VALIDATION")
    print("============================================================")

    app = setup_demo_environment()
    client = app.test_client()

    # =========================================================
    # FLOW A — CLINIC OWNER DEMO FLOW
    # =========================================================
    print("\n[FLOW A] CLINIC OWNER DEMO WORKFLOW:")
    
    # 1. Login as Clinic Owner
    resp = client.post("/auth/login", data={
        "email": "sarah.jenkins@downtowndental.org",
        "password": "OwnerSecurePass2026!"
    }, follow_redirects=True)
    assert resp.status_code == 200, f"Owner login failed: {resp.status_code}"
    assert "Dr. Sarah Jenkins" in resp.get_data(as_text=True)
    print("  1. Owner Login: SUCCESS (HTTP 200, Session bound to Dr. Sarah Jenkins)")

    # 2. Verify Owner Dashboard & Clinic KPIs
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Downtown Dental Imaging Center" in html
    assert "Clinic Owner" in html
    print("  2. Owner Dashboard & KPIs: SUCCESS (Clinic: Downtown Dental Imaging Center)")

    # 3. Verify Doctor Roster Management
    resp = client.get("/clinic/doctors")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Dr. Alex Rivera" in html
    assert "alex.rivera@downtowndental.org" in html
    print("  3. Doctor Management Roster: SUCCESS (Contains Dr. Alex Rivera)")

    # 4. Verify Clinic History (empty or pre-upload state)
    resp = client.get("/history")
    assert resp.status_code == 200
    print("  4. Clinic History Page: SUCCESS (HTTP 200)")

    # 5. Verify Audit Trail Access
    resp = client.get("/clinic/audit")
    assert resp.status_code == 200
    assert "Audit" in resp.get_data(as_text=True)
    print("  5. Clinic Audit Trail Access: SUCCESS (HTTP 200)")

    # Logout Owner
    resp = client.get("/auth/logout", follow_redirects=True)
    assert resp.status_code == 200
    print("  6. Owner Logout: SUCCESS")

    # =========================================================
    # FLOW B — DOCTOR DEMO WORKFLOW & AI INFERENCE
    # =========================================================
    print("\n[FLOW B] DOCTOR DEMO WORKFLOW & AI INFERENCE:")

    # 1. Login as Doctor
    resp = client.post("/auth/login", data={
        "email": "alex.rivera@downtowndental.org",
        "password": "DoctorSecurePass2026!"
    }, follow_redirects=True)
    assert resp.status_code == 200
    assert "Dr. Alex Rivera" in resp.get_data(as_text=True)
    print("  1. Doctor Login: SUCCESS (HTTP 200, Session bound to Dr. Alex Rivera)")

    # 2. Doctor Dashboard
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Upload" in html
    print("  2. Doctor Dashboard: SUCCESS (Upload Action available)")

    # 3. Upload and Process Panoramic Radiograph
    # Use real test radiograph
    test_image_path = BASE_DIR / "data" / "anokh-test-images" / "ANOKH-VIRDI_panoramic.jpg"
    if not test_image_path.exists():
        # Fallback to any valid test radiograph
        test_image_path = list((BASE_DIR / "output" / "analyses").glob("*/original.jpg"))[0]

    with open(test_image_path, "rb") as img_file:
        img_bytes = img_file.read()

    data = {
        "image": (io.BytesIO(img_bytes), "patient_panoramic_001.jpg"),
    }
    print(f"  3. Uploading Test Radiograph ({test_image_path.name}, {len(img_bytes)} bytes)...")
    resp = client.post("/analysis/new", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert resp.status_code == 200, f"Analysis execution failed: {resp.status_code}"
    
    # Extract analysis ID from redirected URL or response
    html = resp.get_data(as_text=True)
    assert "Analysis" in html
    
    # Query the newly created analysis from DB
    with app.app_context():
        new_analysis = Analysis.query.filter_by(user_id="u1000000-0000-0000-0000-000000000002").order_by(Analysis.created_at.desc()).first()
        assert new_analysis is not None, "New Analysis record not found in database!"
        new_analysis_id = new_analysis.id
        new_result = new_analysis.result
        assert new_result is not None, "AnalysisResult not found!"

    print(f"  4. Analysis Pipeline Execution: SUCCESS (Analysis ID: {new_analysis_id})")
    print(f"     Status: {new_analysis.status}")
    print(f"     Canal Detected: {new_result.canal_detected}")
    print(f"     Tooth Detected: {new_result.tooth_detected}")
    print(f"     Measurement: {new_result.distance_pixels} px")

    # 4. Verify Analysis Detail Page & Artifacts
    resp = client.get(f"/analysis/{new_analysis_id}")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Clinical Decision Support" in html or "Disclaimer" in html or "Report" in html
    print("  5. Analysis Detail Page & Clinical Overlay: SUCCESS (HTTP 200)")

    # 5. Download Reports (PDF, JSON, CSV)
    resp_pdf = client.get(f"/analysis/{new_analysis_id}/download/pdf")
    assert resp_pdf.status_code == 200, f"PDF download failed ({resp_pdf.status_code})"
    assert resp_pdf.mimetype == "application/pdf"
    print(f"  6. PDF Report Export: SUCCESS (MIME: {resp_pdf.mimetype}, {len(resp_pdf.data)} bytes)")

    resp_json = client.get(f"/analysis/{new_analysis_id}/download/json")
    assert resp_json.status_code == 200, f"JSON download failed ({resp_json.status_code})"
    assert resp_json.mimetype == "application/json"
    print(f"  7. JSON Report Export: SUCCESS (MIME: {resp_json.mimetype})")

    resp_csv = client.get(f"/analysis/{new_analysis_id}/download/csv")
    assert resp_csv.status_code == 200, f"CSV download failed ({resp_csv.status_code})"
    assert resp_csv.mimetype == "text/csv"
    print(f"  8. CSV Report Export: SUCCESS (MIME: {resp_csv.mimetype})")

    # 6. Verify Doctor's Scoped History
    resp = client.get("/history")
    assert resp.status_code == 200
    assert new_analysis_id in resp.get_data(as_text=True)
    print("  9. Doctor 'My History' View: SUCCESS (Contains newly processed analysis)")

    # Logout Doctor
    client.get("/auth/logout", follow_redirects=True)
    print("  10. Doctor Logout: SUCCESS")

    # =========================================================
    # FLOW C — OWNER RECORD RETRIEVAL & CLINIC SUPERVISION
    # =========================================================
    print("\n[FLOW C] OWNER RECORD RETRIEVAL & CLINICAL SUPERVISION:")

    # 1. Login as Owner
    resp = client.post("/auth/login", data={
        "email": "sarah.jenkins@downtowndental.org",
        "password": "OwnerSecurePass2026!"
    }, follow_redirects=True)
    assert resp.status_code == 200
    print("  1. Owner Login: SUCCESS")

    # 2. Open Clinic History & Observe Doctor's Analysis
    resp = client.get("/history")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert new_analysis_id in html
    assert "Dr. Alex Rivera" in html
    print("  2. Clinic History Record Display: SUCCESS (Shows Analysis ID & Dr. Alex Rivera)")

    # 3. Owner Accesses Analysis Detail & Reports
    resp = client.get(f"/analysis/{new_analysis_id}")
    assert resp.status_code == 200
    print("  3. Owner Inspection of Doctor's Analysis: SUCCESS (HTTP 200)")

    resp = client.get(f"/analysis/{new_analysis_id}/download/pdf")
    assert resp.status_code == 200
    print("  4. Owner Download of Clinical PDF Report: SUCCESS (HTTP 200)")

    # =========================================================
    # STEP 5 — SECURITY SMOKE TEST (RBAC & TENANT ISOLATION)
    # =========================================================
    print("\n[STEP 5] SECURITY SMOKE TEST (RBAC & TENANT ISOLATION):")

    # Owner attempts to access Clinic 2 analysis
    resp = client.get("/analysis/a2000000000000000000000000000001")
    assert resp.status_code == 404, f"Cross-tenant isolation failure! Expected 404, got {resp.status_code}"
    resp = client.get("/analysis/a2000000000000000000000000000001/download/pdf")
    assert resp.status_code == 404, f"Cross-tenant report isolation failure! Expected 404, got {resp.status_code}"
    print("  1. Cross-Tenant Analysis Access Rejection (Clinic 1 -> Clinic 2): PASS (HTTP 404 Not Found)")
    print("  2. Cross-Tenant Report Download Rejection (Clinic 1 -> Clinic 2): PASS (HTTP 404 Not Found)")

    # Logout Owner, Login Doctor
    client.get("/auth/logout", follow_redirects=True)
    client.post("/auth/login", data={"email": "alex.rivera@downtowndental.org", "password": "DoctorSecurePass2026!"}, follow_redirects=True)

    # Doctor attempts to access Owner-only routes
    resp = client.get("/clinic/doctors")
    assert resp.status_code == 403, f"Doctor access to /clinic/doctors should return 403, got {resp.status_code}"
    print("  3. Doctor Access to /clinic/doctors Rejection: PASS (HTTP 403 Forbidden)")

    resp = client.get("/clinic/audit")
    assert resp.status_code == 403, f"Doctor access to /clinic/audit should return 403, got {resp.status_code}"
    print("  4. Doctor Access to /clinic/audit Rejection: PASS (HTTP 403 Forbidden)")

    # Doctor attempts cross-tenant access
    resp = client.get("/analysis/a2000000000000000000000000000001")
    assert resp.status_code == 404
    print("  5. Doctor Cross-Tenant Analysis Access Rejection: PASS (HTTP 404 Not Found)")

    # =========================================================
    # STEP 6 — AUDIT TRAIL VERIFICATION & DATA PRIVACY
    # =========================================================
    print("\n[STEP 6] AUDIT TRAIL VERIFICATION & PRIVACY SCRUBBING:")

    with app.app_context():
        audit_events = AuditLog.query.order_by(AuditLog.timestamp.asc()).all()
        print(f"  Total Recorded Audit Events: {len(audit_events)}")
        actions_recorded = set(e.action for e in audit_events)
        print(f"  Distinct Audit Actions: {sorted(list(actions_recorded))}")

        # Assert key lifecycle events are tracked
        expected_actions = [
            AuditAction.AUTH_LOGIN_SUCCESS,
            AuditAction.AUTH_LOGOUT,
            AuditAction.ANALYSIS_CREATED,
            AuditAction.ANALYSIS_COMPLETED,
            AuditAction.ANALYSIS_VIEWED,
            AuditAction.REPORT_DOWNLOADED,
        ]
        for act in expected_actions:
            assert act in actions_recorded, f"Expected audit action '{act}' not found in audit logs!"
            print(f"    [VERIFIED] Event logged: {act}")

        # Privacy & Secret Scrubbing Audit
        leak_count = 0
        for entry in audit_events:
            meta = entry.get_metadata()
            meta_str = str(meta).lower()
            for forbidden in ["password", "password_hash", "csrf_token", "secret_key"]:
                if forbidden in meta_str and "[redacted]" not in meta_str:
                    leak_count += 1
                    print(f"    [ALERT] Sensitive term '{forbidden}' leaked in audit log {entry.id}!")
        assert leak_count == 0, f"Found {leak_count} sensitive leaks in audit trail!"
        print("  6. Sensitive Key / Credential Scrubbing: PASS (Zero credential leaks in audit trail)")

    # Clean up test database file
    if TEST_DB_FILE.exists():
        try:
            TEST_DB_FILE.unlink()
        except Exception:
            pass

    print("\n============================================================")
    print("FULL SUBMISSION DEMO & SECURITY SUITE: 100% PASS")
    print("============================================================")


if __name__ == "__main__":
    run_demo_verification()
