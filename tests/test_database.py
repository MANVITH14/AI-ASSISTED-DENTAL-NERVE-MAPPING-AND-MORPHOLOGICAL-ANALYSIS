"""
Phase 1 Database and Models Test Suite.

Verifies:
1. Application factory creates successfully
2. Database initialization works
3. User model can be created with password hashing
4. User email uniqueness is enforced
5. Analysis foreign key relationship works
6. AnalysisResult one-to-one relationship works
7. Cascading deletion behaves correctly
"""

import pytest
from sqlalchemy.exc import IntegrityError

from webapp import create_app, db
from webapp.models import User, Analysis, AnalysisResult


@pytest.fixture
def app():
    """Create and configure a clean application instance for each test."""
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    """Test client for the application."""
    return app.test_client()


def test_app_factory_creates_successfully(app):
    """1. Test that create_app factory produces a valid Flask application in testing mode."""
    assert app is not None
    assert app.config["TESTING"] is True
    assert app.config["SQLALCHEMY_DATABASE_URI"] == "sqlite:///:memory:"


def test_database_initialization(app):
    """2. Test that database initialization creates all three expected tables."""
    with app.app_context():
        engine = db.engine
        inspector = db.inspect(engine)
        table_names = inspector.get_table_names()

        assert "users" in table_names
        assert "analyses" in table_names
        assert "analysis_results" in table_names


def test_user_creation_and_password_hashing(app):
    """3. Test that a User model can be created and passwords are cryptographic hashes."""
    with app.app_context():
        user = User(
            name="Dr. Sarah Connor",
            email="sarah.connor@hospital.org",
            password="SecureHospitalPassword123!",
        )
        db.session.add(user)
        db.session.commit()

        retrieved = User.query.filter_by(email="sarah.connor@hospital.org").first()
        assert retrieved is not None
        assert retrieved.name == "Dr. Sarah Connor"
        assert retrieved.email == "sarah.connor@hospital.org"
        assert retrieved.is_active is True
        assert retrieved.password_hash != "SecureHospitalPassword123!"
        assert retrieved.password_hash.startswith("pbkdf2:sha256")
        assert retrieved.check_password("SecureHospitalPassword123!") is True
        assert retrieved.check_password("WrongPassword") is False


def test_user_email_uniqueness_enforced(app):
    """4. Test that duplicate emails are rejected by the database unique constraint."""
    with app.app_context():
        user1 = User(
            name="User One",
            email="duplicate@clinic.org",
            password="Password1!",
        )
        db.session.add(user1)
        db.session.commit()

        user2 = User(
            name="User Two",
            email="DUPLICATE@CLINIC.ORG",  # normalized to lowercase
            password="Password2!",
        )
        db.session.add(user2)
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()


def test_analysis_foreign_key_relationship(app):
    """5. Test that Analysis records link to User via foreign key and relationships work."""
    with app.app_context():
        user = User(
            name="Dr. John Watson",
            email="watson@bakerstreet.co.uk",
            password="DoctorPassword123!",
        )
        db.session.add(user)
        db.session.commit()

        analysis = Analysis(
            user_id=user.id,
            original_filename="patient_panoramic_001.png",
            stored_filename="uuid_001.png",
            storage_dir="output/analyses/uuid_001",
            status=Analysis.STATUS_QUEUED,
        )
        db.session.add(analysis)
        db.session.commit()

        retrieved_user = db.session.get(User, user.id)
        assert retrieved_user.analyses.count() == 1
        retrieved_analysis = retrieved_user.analyses.first()
        assert retrieved_analysis.original_filename == "patient_panoramic_001.png"
        assert retrieved_analysis.user.email == "watson@bakerstreet.co.uk"
        assert retrieved_analysis.status == Analysis.STATUS_QUEUED


def test_analysis_result_one_to_one_relationship(app):
    """6. Test that Analysis and AnalysisResult have a working 1-to-1 relationship."""
    with app.app_context():
        user = User(name="Dr. House", email="house@diagnostics.org", password="Pass!")
        db.session.add(user)
        db.session.commit()

        analysis = Analysis(
            user_id=user.id,
            original_filename="mandible_xray.png",
            stored_filename="uuid_002.png",
            storage_dir="output/analyses/uuid_002",
        )
        db.session.add(analysis)
        db.session.commit()

        result = AnalysisResult(
            analysis_id=analysis.id,
            canal_detected=True,
            tooth_detected=True,
            measurement_available=True,
            distance_pixels=14.85,
            tooth_centerline_distance_pixels=18.42,
            overlay_path="output/analyses/uuid_002/clinical_overlay.png",
            pdf_path="output/analyses/uuid_002/report.pdf",
        )
        result.set_detection_summary({"Mandibular Canal": 1, "Impacted Tooth": 1})
        result.set_clinical_summary({"canal_detected": True, "recommendation": "Review"})
        db.session.add(result)
        db.session.commit()

        retrieved_analysis = db.session.get(Analysis, analysis.id)
        assert retrieved_analysis.result is not None
        assert retrieved_analysis.result.canal_detected is True
        assert retrieved_analysis.result.distance_pixels == 14.85
        assert retrieved_analysis.result.get_detection_summary() == {
            "Mandibular Canal": 1,
            "Impacted Tooth": 1,
        }
        assert retrieved_analysis.result.get_clinical_summary()["recommendation"] == "Review"


def test_cascading_deletion_behavior(app):
    """7. Test deletion policies: Analysis cascades to AnalysisResult, preserving clinical records."""
    with app.app_context():
        user = User(name="Dr. Delete", email="delete.me@test.org", password="Pass!")
        db.session.add(user)
        db.session.commit()

        analysis = Analysis(
            user_id=user.id,
            original_filename="scan_delete.png",
            stored_filename="scan_uuid.png",
            storage_dir="output/analyses/delete",
        )
        db.session.add(analysis)
        db.session.commit()

        result = AnalysisResult(
            analysis_id=analysis.id,
            canal_detected=True,
            measurement_available=False,
        )
        db.session.add(result)
        db.session.commit()

        analysis_id = analysis.id
        result_id = result.id

        # Verify all records exist
        assert db.session.get(Analysis, analysis_id) is not None
        assert db.session.get(AnalysisResult, result_id) is not None

        # Deleting an Analysis cascades to delete its subordinate AnalysisResult
        db.session.delete(analysis)
        db.session.commit()

        # Verify cascade removed subordinate child result
        assert db.session.get(Analysis, analysis_id) is None
        assert db.session.get(AnalysisResult, result_id) is None
