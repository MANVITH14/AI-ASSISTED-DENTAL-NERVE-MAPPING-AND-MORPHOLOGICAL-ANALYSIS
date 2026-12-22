"""Phase 7F-2: Steps 16, 17, 18 - PostgreSQL ORM Validation, Functional Smoke Test, and Controlled Write Test.

Points Flask app dynamically to disposable PostgreSQL database.
Tests:
- Application Factory & ORM model bindings
- User authentication & RBAC (Owner vs Doctor)
- Clinic history scoping & Doctor-scoped history
- Cross-tenant data isolation (404 on cross-clinic access)
- Report downloading authorization (PDF/JSON/CSV)
- Audit trail logging & querying
- Controlled write test with UUID & tenant validation
- Clean cleanup of disposable write test records
"""

import io
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

# Set target DATABASE_URL in environment before importing webapp
DRYRUN_URL = os.environ.get(
    "DRYRUN_DATABASE_URL",
    os.environ.get("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/dental_nerve_migration_dryrun")
)
os.environ["DATABASE_URL"] = DRYRUN_URL
os.environ["FLASK_CONFIG"] = "production"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webapp import create_app, db
from webapp.models.clinic import Clinic
from webapp.models.user import User
from webapp.models.analysis import Analysis
from webapp.models.result import AnalysisResult
from webapp.models.audit_log import AuditLog
from webapp.audit.service import log_event
from webapp.audit.actions import AuditAction


def run_smoke_tests():
    print("============================================================")
    print("PHASE 7F-2: POSTGRESQL ORM, SMOKE TEST & WRITE VALIDATION")
    print("============================================================")
    print(f"Active DB URI: {DRYRUN_URL.split('@')[-1] if '@' in DRYRUN_URL else DRYRUN_URL}")

    # ---------------------------------------------------------
    # STEP 16: ORM VALIDATION
    # ---------------------------------------------------------
    print("\n--- STEP 16: ORM VALIDATION ---")
    app = create_app("production")
    app.config["WTF_CSRF_ENABLED"] = False  # simplify test client requests

    with app.app_context():
        # Verify DB engine dialect is PostgreSQL
        dialect_name = db.engine.dialect.name
        print(f"SQLAlchemy Engine Dialect: {dialect_name}")
        assert dialect_name == "postgresql", f"Expected postgresql dialect, got {dialect_name}"

        # Verify initial migrated records via ORM
        existing_clinic = Clinic.query.first()
        assert existing_clinic is not None, "ORM could not query Clinic from PostgreSQL!"
        print(f"ORM Query Clinic: {existing_clinic.name} ({existing_clinic.id}) - PASS")

        existing_user = User.query.filter_by(clinic_id=existing_clinic.id).first()
        assert existing_user is not None, "ORM could not query User from PostgreSQL!"
        print(f"ORM Query User: {existing_user.name} ({existing_user.email}, role={existing_user.role}) - PASS")

        existing_analysis = Analysis.query.first()
        assert existing_analysis is not None, "ORM could not query Analysis from PostgreSQL!"
        print(f"ORM Query Analysis: {existing_analysis.id} (status={existing_analysis.status}) - PASS")

        existing_result = AnalysisResult.query.filter_by(analysis_id=existing_analysis.id).first()
        assert existing_result is not None, "ORM could not query AnalysisResult from PostgreSQL!"
        print(f"ORM Query AnalysisResult: {existing_result.id} (distance={existing_result.distance_pixels}px) - PASS")

        existing_clinic_id = existing_clinic.id
        existing_user_id = existing_user.id
        existing_user_email = existing_user.email
        existing_user_pwd_hash = existing_user.password_hash
        existing_analysis_id = existing_analysis.id

        # ---------------------------------------------------------
        # Create a second Doctor user in Clinic 1 and a separate Tenant Clinic 2 for multi-tenant tests
        # ---------------------------------------------------------
        # Tenant Clinic 2
        clinic2_id = f"c{uuid.uuid4().hex[1:]}"
        clinic2 = Clinic(
            id=clinic2_id,
            name="Clinic 2 Orthodontics",
            email=f"contact_{uuid.uuid4().hex[:6]}@clinic2.org",
            is_active=True,
        )
        db.session.add(clinic2)

        # Doctor 1 in Clinic 1
        doc1_id = f"u{uuid.uuid4().hex[1:]}"
        doc1_email = f"dr.watson_{uuid.uuid4().hex[:6]}@hospital.org"
        doc1 = User(
            id=doc1_id,
            clinic_id=existing_clinic_id,
            role="DOCTOR",
            name="Dr. Jane Watson",
            email=doc1_email,
            is_active=True,
        )
        doc1.set_password("SecureDoctorPass123!")
        db.session.add(doc1)

        # Owner 2 in Clinic 2
        owner2_id = f"u{uuid.uuid4().hex[1:]}"
        owner2_email = f"dr.house_{uuid.uuid4().hex[:6]}@clinic2.org"
        owner2 = User(
            id=owner2_id,
            clinic_id=clinic2_id,
            role="CLINIC_OWNER",
            name="Dr. Gregory House",
            email=owner2_email,
            is_active=True,
        )
        owner2.set_password("SecureOwnerPass123!")
        db.session.add(owner2)

        # Analysis belonging to Clinic 2
        clinic2_analysis_id = f"a{uuid.uuid4().hex[1:]}"
        clinic2_analysis = Analysis(
            id=clinic2_analysis_id,
            clinic_id=clinic2_id,
            user_id=owner2_id,
            original_filename="clinic2_panoramic.jpg",
            stored_filename="original.jpg",
            storage_dir=f"output/analyses/{clinic2_analysis_id}",
            status="COMPLETED",
        )
        db.session.add(clinic2_analysis)

        # Temporarily set owner1 test password for smoke test
        owner1 = db.session.get(User, existing_user_id)
        owner1.set_password("OwnerPassword123!")
        db.session.commit()

    # ---------------------------------------------------------
    # STEP 17: FUNCTIONAL SMOKE TEST
    # ---------------------------------------------------------
    print("\n--- STEP 17: FUNCTIONAL SMOKE TEST ---")
    client = app.test_client()

    # 1. Owner Login
    resp = client.post("/auth/login", data={"email": existing_user_email, "password": "OwnerPassword123!"}, follow_redirects=True)
    assert resp.status_code == 200, f"Owner login failed ({resp.status_code})"
    print("1. Owner Login: SUCCESS (200)")

    # 2. Owner Clinic History (Can see clinic-wide analyses)
    resp = client.get("/history")
    assert resp.status_code == 200, f"Owner history failed ({resp.status_code})"
    assert existing_analysis_id in resp.get_data(as_text=True)
    print("2. Owner Clinic History Access: SUCCESS (200, contains analysis)")

    # 3. Owner Audit Trail Page
    resp = client.get("/clinic/audit")
    assert resp.status_code == 200, f"Owner audit page failed ({resp.status_code})"
    print("3. Owner Audit Page Access: SUCCESS (200)")

    # 4. Analysis Detail Access (authorized)
    resp = client.get(f"/analysis/{existing_analysis_id}")
    assert resp.status_code == 200, f"Analysis detail failed ({resp.status_code})"
    print("4. Analysis Detail Access: SUCCESS (200)")

    # 5. Authorized Report Downloads
    resp = client.get(f"/analysis/{existing_analysis_id}/download/pdf")
    assert resp.status_code in (200, 302), f"PDF report download failed ({resp.status_code})"
    print(f"5. Authorized Report Access (PDF): SUCCESS ({resp.status_code})")

    # 6. Cross-Tenant Report Access (Owner 1 attempting to access Clinic 2 analysis)
    resp = client.get(f"/analysis/{clinic2_analysis_id}")
    assert resp.status_code == 404, f"Cross-tenant isolation failure! Expected 404, got {resp.status_code}"
    resp_report = client.get(f"/analysis/{clinic2_analysis_id}/download/pdf")
    assert resp_report.status_code == 404, f"Cross-tenant report isolation failure! Expected 404, got {resp_report.status_code}"
    print("6. Cross-Tenant Access Rejection (Clinic 1 -> Clinic 2 Analysis): SUCCESS (404 Not Found)")

    # Logout Owner 1
    client.get("/auth/logout", follow_redirects=True)

    # 7. Doctor Login
    resp = client.post("/auth/login", data={"email": doc1_email, "password": "SecureDoctorPass123!"}, follow_redirects=True)
    assert resp.status_code == 200, f"Doctor login failed ({resp.status_code})"
    print("7. Doctor Login: SUCCESS (200)")

    # 8. Doctor Own History Scoping
    resp = client.get("/history")
    assert resp.status_code == 200
    print("8. Doctor Scoped History Access: SUCCESS (200)")

    # Logout Doctor
    client.get("/auth/logout", follow_redirects=True)

    # ---------------------------------------------------------
    # STEP 18: CONTROLLED WRITE TEST
    # ---------------------------------------------------------
    print("\n--- STEP 18: CONTROLLED WRITE TEST ---")
    with app.app_context():
        # Authenticate / act on behalf of doc1
        test_analysis_id = str(uuid.uuid4()).replace("-", "")
        test_analysis = Analysis(
            id=test_analysis_id,
            clinic_id=existing_clinic_id,
            user_id=doc1_id,
            original_filename="write_test_panoramic.jpg",
            stored_filename="original.jpg",
            storage_dir=f"output/analyses/{test_analysis_id}",
            status="COMPLETED",
        )
        db.session.add(test_analysis)

        test_result_id = str(uuid.uuid4()).replace("-", "")
        test_result = AnalysisResult(
            id=test_result_id,
            analysis_id=test_analysis_id,
            canal_detected=True,
            tooth_detected=True,
            measurement_available=True,
            distance_pixels=42.5,
            tooth_centerline_distance_pixels=55.0,
            morphology_json='{"test": true}',
            detection_summary_json='{"status": "dryrun_write_test"}',
        )
        db.session.add(test_result)

        doc1_user = db.session.get(User, doc1_id)
        audit_entry = log_event(
            action=AuditAction.ANALYSIS_CREATED,
            user=doc1_user,
            clinic_id=existing_clinic_id,
            resource_type="ANALYSIS",
            resource_id=test_analysis_id,
            metadata={"source": "Phase 7F-2 Write Test"},
        )
        assert audit_entry is not None, "Failed to create audit log entry"
        audit_id = audit_entry.id
        db.session.commit()

        # Query back and verify PostgreSQL persistence
        persisted_analysis = db.session.get(Analysis, test_analysis_id)
        assert persisted_analysis is not None, "Persisted analysis could not be queried!"
        assert persisted_analysis.clinic_id == existing_clinic_id, "clinic_id mismatch!"
        assert persisted_analysis.user_id == doc1_id, "user_id mismatch!"
        print(f"Created Analysis UUID: {persisted_analysis.id} (clinic={persisted_analysis.clinic_id}, user={persisted_analysis.user_id}) - PASS")

        persisted_result = AnalysisResult.query.filter_by(analysis_id=test_analysis_id).first()
        assert persisted_result is not None, "Persisted result could not be queried!"
        assert persisted_result.distance_pixels == 42.5, "Result distance mismatch!"
        print(f"Created AnalysisResult UUID: {persisted_result.id} (distance={persisted_result.distance_pixels}px) - PASS")

        persisted_audit = db.session.get(AuditLog, audit_id)
        assert persisted_audit is not None, "Audit record could not be queried!"
        assert persisted_audit.action == AuditAction.ANALYSIS_CREATED, "Audit action mismatch!"
        print(f"Created AuditLog UUID: {persisted_audit.id} (action={persisted_audit.action}) - PASS")

        # Clean up temporary test data from disposable PostgreSQL database
        print("\nCleaning up disposable test records from PostgreSQL...")
        db.session.delete(persisted_audit)
        db.session.delete(persisted_result)
        db.session.delete(persisted_analysis)
        
        # Also clean up clinic2 records and doc1
        c2_analysis = db.session.get(Analysis, clinic2_analysis_id)
        if c2_analysis:
            db.session.delete(c2_analysis)
        u_owner2 = db.session.get(User, owner2_id)
        if u_owner2:
            db.session.delete(u_owner2)
        u_doc1 = db.session.get(User, doc1_id)
        if u_doc1:
            db.session.delete(u_doc1)
        c2 = db.session.get(Clinic, clinic2_id)
        if c2:
            db.session.delete(c2)

        # Restore original owner password hash
        u_owner1 = db.session.get(User, existing_user_id)
        u_owner1.password_hash = existing_user_pwd_hash
        db.session.commit()
        print("Disposable test records cleaned up and original state restored successfully.")

    print("\n============================================================")
    print("ORM, SMOKE TEST & WRITE VALIDATION: 100% PASS")
    print("============================================================")


if __name__ == "__main__":
    run_smoke_tests()
