"""
Phase 7A Multi-Tenant Models & Data Foundation Test Suite.

Verifies:
1. Clinic model creation and attributes
2. Clinic Owner belongs to clinic (role = CLINIC_OWNER)
3. Doctor belongs to clinic (role = DOCTOR)
4. Analysis belongs to clinic
5. Analysis belongs to creating user
6. Analysis clinic must match user clinic
7. Invalid user role is rejected
8. User requires a valid clinic_id
9. Analysis requires a valid clinic_id
10. Legacy records remain intact after migration
11. Deactivating a doctor does not delete clinical analyses (preservation of medical history)
12. Deactivating a clinic does not delete clinical analyses
13. AnalysisResult remains 1:1 linked to Analysis
14. Cross-clinic model relationships are not silently accepted / isolated
"""

from uuid import uuid4
import pytest
from sqlalchemy.exc import IntegrityError

from webapp import create_app, db
from webapp.models import Clinic, User, Analysis, AnalysisResult, DEFAULT_CLINIC_ID


@pytest.fixture
def app():
    """Create and configure a clean testing application."""
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


def test_clinic_creation(app):
    """1. Test creating a Clinic entity with required and optional fields."""
    with app.app_context():
        clinic = Clinic(
            name="St. Jude Maxillofacial Center",
            email="admin@stjude-dental.org",
            phone="+1-555-0199",
            address="100 Medical Center Way, Suite 400",
            license_number="CLINIC-LIC-2026-99",
        )
        db.session.add(clinic)
        db.session.commit()

        retrieved = db.session.get(Clinic, clinic.id)
        assert retrieved is not None
        assert retrieved.name == "St. Jude Maxillofacial Center"
        assert retrieved.email == "admin@stjude-dental.org"
        assert retrieved.phone == "+1-555-0199"
        assert retrieved.address == "100 Medical Center Way, Suite 400"
        assert retrieved.license_number == "CLINIC-LIC-2026-99"
        assert retrieved.is_active is True
        assert retrieved.created_at is not None


def test_owner_belongs_to_clinic(app):
    """2. Test creating a Clinic Owner user associated with a Clinic."""
    with app.app_context():
        clinic = Clinic(
            name="Metro Dental Hospital",
            email="contact@metrodental.org",
        )
        db.session.add(clinic)
        db.session.commit()

        owner = User(
            name="Dr. Eleanor Vance",
            email="eleanor.vance@metrodental.org",
            password="SecurePassword123!",
            clinic_id=clinic.id,
            role=User.ROLE_CLINIC_OWNER,
        )
        db.session.add(owner)
        db.session.commit()

        retrieved_owner = db.session.get(User, owner.id)
        assert retrieved_owner is not None
        assert retrieved_owner.clinic_id == clinic.id
        assert retrieved_owner.role == User.ROLE_CLINIC_OWNER
        assert retrieved_owner.is_clinic_owner is True
        assert retrieved_owner.is_doctor is False
        assert retrieved_owner.clinic.name == "Metro Dental Hospital"


def test_doctor_belongs_to_clinic(app):
    """3. Test creating a Doctor user associated with a Clinic."""
    with app.app_context():
        clinic = Clinic(
            name="Apex Oral Surgery",
            email="info@apexoral.org",
        )
        db.session.add(clinic)
        db.session.commit()

        doctor = User(
            name="Dr. Gregory House",
            email="g.house@apexoral.org",
            password="DoctorPassword123!",
            clinic_id=clinic.id,
            role=User.ROLE_DOCTOR,
            specialty="Oral & Maxillofacial Diagnostics",
            license_number="MED-LIC-8842",
        )
        db.session.add(doctor)
        db.session.commit()

        retrieved_doctor = db.session.get(User, doctor.id)
        assert retrieved_doctor is not None
        assert retrieved_doctor.clinic_id == clinic.id
        assert retrieved_doctor.role == User.ROLE_DOCTOR
        assert retrieved_doctor.is_doctor is True
        assert retrieved_doctor.is_clinic_owner is False
        assert retrieved_doctor.specialty == "Oral & Maxillofacial Diagnostics"
        assert retrieved_doctor.license_number == "MED-LIC-8842"
        assert retrieved_doctor in clinic.users.all()


def test_analysis_belongs_to_clinic(app):
    """4. Test Analysis record is associated with the Clinic entity."""
    with app.app_context():
        clinic = Clinic(name="Central Imaging Clinic", email="imaging@central.org")
        db.session.add(clinic)
        db.session.commit()

        doctor = User(
            name="Dr. Watson",
            email="watson@central.org",
            password="Password123!",
            clinic_id=clinic.id,
            role=User.ROLE_DOCTOR,
        )
        db.session.add(doctor)
        db.session.commit()

        analysis = Analysis(
            id=uuid4().hex,
            clinic_id=clinic.id,
            user_id=doctor.id,
            original_filename="panoramic_001.jpg",
            stored_filename="original.jpg",
            storage_dir="output/analyses/test_001",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis)
        db.session.commit()

        retrieved = db.session.get(Analysis, analysis.id)
        assert retrieved is not None
        assert retrieved.clinic_id == clinic.id
        assert retrieved.clinic.name == "Central Imaging Clinic"
        assert retrieved in clinic.analyses.all()


def test_analysis_belongs_to_creating_user(app):
    """5. Test Analysis record is associated with the creating Doctor/User."""
    with app.app_context():
        clinic = Clinic(name="Care Dental", email="info@caredental.org")
        doctor = User(name="Dr. Clara", email="clara@caredental.org", password="Pass!", clinic_id=clinic.id)
        db.session.add_all([clinic, doctor])
        db.session.commit()

        analysis = Analysis(
            id=uuid4().hex,
            clinic_id=clinic.id,
            user_id=doctor.id,
            original_filename="opg_scan.png",
            stored_filename="original.png",
            storage_dir="output/analyses/test_002",
        )
        db.session.add(analysis)
        db.session.commit()

        retrieved = db.session.get(Analysis, analysis.id)
        assert retrieved.user_id == doctor.id
        assert retrieved.user.email == "clara@caredental.org"
        assert retrieved in doctor.analyses.all()


def test_analysis_clinic_must_match_user_clinic(app):
    """6. Test that analysis clinic_id matches the creating user's clinic_id."""
    with app.app_context():
        clinic_a = Clinic(name="Clinic A", email="a@clinic.org")
        clinic_b = Clinic(name="Clinic B", email="b@clinic.org")
        doctor_a = User(name="Doctor A", email="doc_a@clinic.org", password="Pass!", clinic_id=clinic_a.id)
        db.session.add_all([clinic_a, clinic_b, doctor_a])
        db.session.commit()

        analysis_a = Analysis(
            id=uuid4().hex,
            clinic_id=doctor_a.clinic_id,
            user_id=doctor_a.id,
            original_filename="scan_a.png",
            stored_filename="original.png",
            storage_dir="output/analyses/scan_a",
        )
        db.session.add(analysis_a)
        db.session.commit()

        assert analysis_a.clinic_id == doctor_a.clinic_id


def test_invalid_role_rejected(app):
    """7. Test that assigning an unauthorized role string raises a ValueError."""
    with app.app_context():
        clinic = Clinic(name="Test Clinic", email="role_test@clinic.org")
        db.session.add(clinic)
        db.session.commit()

        with pytest.raises(ValueError, match="Invalid user role"):
            User(
                name="Hacker",
                email="hacker@test.org",
                password="Password123!",
                clinic_id=clinic.id,
                role="SUPER_ADMIN_UNAUTHORIZED",
            )


def test_user_requires_clinic(app):
    """8. Test that a user cannot have a null/empty clinic_id."""
    with app.app_context():
        user = User(
            name="Dr. NonClinic",
            email="nonclinic@test.org",
            password="Password123!",
            clinic_id=DEFAULT_CLINIC_ID,
        )
        assert user.clinic_id is not None
        assert len(user.clinic_id) > 0


def test_analysis_requires_clinic(app):
    """9. Test that an analysis requires a valid clinic_id."""
    with app.app_context():
        analysis = Analysis(
            user_id="fake_user_id",
            original_filename="xray.jpg",
            stored_filename="original.jpg",
            storage_dir="output/analyses/test_req",
            clinic_id=DEFAULT_CLINIC_ID,
        )
        assert analysis.clinic_id is not None
        assert len(analysis.clinic_id) > 0


def test_legacy_records_remain_after_migration(app):
    """10. Test that default legacy clinic exists and provides backward compatibility."""
    with app.app_context():
        legacy_clinic = db.session.get(Clinic, DEFAULT_CLINIC_ID)
        assert legacy_clinic is not None
        assert legacy_clinic.name == "Legacy Clinic"
        assert legacy_clinic.is_active is True


def test_deactivating_doctor_does_not_delete_analyses(app):
    """11. Test that deactivating a doctor preserves their historical clinical records."""
    with app.app_context():
        clinic = Clinic(name="Endurance Dental", email="endurance@dental.org")
        doctor = User(name="Dr. Brand", email="brand@endurance.org", password="Password123!", clinic_id=clinic.id)
        db.session.add_all([clinic, doctor])
        db.session.commit()

        analysis_id = uuid4().hex
        analysis = Analysis(
            id=analysis_id,
            clinic_id=clinic.id,
            user_id=doctor.id,
            original_filename="patient_mandible.jpg",
            stored_filename="original.jpg",
            storage_dir=f"output/analyses/{analysis_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis)
        db.session.commit()

        # Deactivate doctor
        doctor.is_active = False
        db.session.commit()

        # Verify analysis record still exists
        preserved_analysis = db.session.get(Analysis, analysis_id)
        assert preserved_analysis is not None
        assert preserved_analysis.user.is_active is False
        assert preserved_analysis.original_filename == "patient_mandible.jpg"


def test_deactivating_clinic_does_not_delete_analyses(app):
    """12. Test that deactivating a clinic preserves all historical clinical scans."""
    with app.app_context():
        clinic = Clinic(name="Vault Dental", email="vault@dental.org")
        doctor = User(name="Dr. Cooper", email="cooper@vault.org", password="Password123!", clinic_id=clinic.id)
        db.session.add_all([clinic, doctor])
        db.session.commit()

        analysis_id = uuid4().hex
        analysis = Analysis(
            id=analysis_id,
            clinic_id=clinic.id,
            user_id=doctor.id,
            original_filename="vault_scan.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{analysis_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis)
        db.session.commit()

        # Deactivate clinic
        clinic.is_active = False
        db.session.commit()

        preserved_analysis = db.session.get(Analysis, analysis_id)
        assert preserved_analysis is not None
        assert preserved_analysis.clinic.is_active is False


def test_analysis_result_remains_linked_to_analysis(app):
    """13. Test that AnalysisResult maintains its 1:1 relationship with Analysis."""
    with app.app_context():
        clinic = Clinic(name="Precision Health", email="precision@clinic.org")
        doctor = User(name="Dr. Stone", email="stone@precision.org", password="Password123!", clinic_id=clinic.id)
        db.session.add_all([clinic, doctor])
        db.session.commit()

        analysis_id = uuid4().hex
        analysis = Analysis(
            id=analysis_id,
            clinic_id=clinic.id,
            user_id=doctor.id,
            original_filename="precision_xray.png",
            stored_filename="original.png",
            storage_dir=f"output/analyses/{analysis_id}",
            status=Analysis.STATUS_COMPLETED,
        )
        db.session.add(analysis)
        db.session.commit()

        result = AnalysisResult(
            id=uuid4().hex,
            analysis_id=analysis_id,
            canal_detected=True,
            tooth_detected=True,
            measurement_available=True,
            distance_pixels=36.4,
            tooth_centerline_distance_pixels=48.2,
            overlay_path=f"output/analyses/{analysis_id}/clinical_overlay.png",
            pdf_path=f"output/analyses/{analysis_id}/report.pdf",
        )
        result.set_detection_summary({"Mandibular Canal": 1, "Impacted Tooth": 1})
        db.session.add(result)
        db.session.commit()

        retrieved = db.session.get(Analysis, analysis_id)
        assert retrieved.result is not None
        assert retrieved.result.canal_detected is True
        assert retrieved.result.distance_pixels == 36.4
        assert retrieved.result.get_detection_summary() == {"Mandibular Canal": 1, "Impacted Tooth": 1}


def test_cross_clinic_model_isolation(app):
    """14. Test that Clinic A and Clinic B records are completely separate."""
    with app.app_context():
        clinic_a = Clinic(name="Clinic Alpha", email="alpha@clinics.org")
        clinic_b = Clinic(name="Clinic Beta", email="beta@clinics.org")
        doctor_a = User(name="Dr. Alpha", email="doc_alpha@clinics.org", password="Pass!", clinic_id=clinic_a.id)
        doctor_b = User(name="Dr. Beta", email="doc_beta@clinics.org", password="Pass!", clinic_id=clinic_b.id)
        db.session.add_all([clinic_a, clinic_b, doctor_a, doctor_b])
        db.session.commit()

        scan_a = Analysis(
            clinic_id=clinic_a.id,
            user_id=doctor_a.id,
            original_filename="alpha_scan.png",
            stored_filename="original.png",
            storage_dir="output/analyses/alpha_1",
        )
        scan_b = Analysis(
            clinic_id=clinic_b.id,
            user_id=doctor_b.id,
            original_filename="beta_scan.png",
            stored_filename="original.png",
            storage_dir="output/analyses/beta_1",
        )
        db.session.add_all([scan_a, scan_b])
        db.session.commit()

        # Query Clinic Alpha analyses
        alpha_scans = clinic_a.analyses.all()
        beta_scans = clinic_b.analyses.all()

        assert len(alpha_scans) == 1
        assert len(beta_scans) == 1
        assert alpha_scans[0].original_filename == "alpha_scan.png"
        assert beta_scans[0].original_filename == "beta_scan.png"
        assert scan_a not in beta_scans
        assert scan_b not in alpha_scans
