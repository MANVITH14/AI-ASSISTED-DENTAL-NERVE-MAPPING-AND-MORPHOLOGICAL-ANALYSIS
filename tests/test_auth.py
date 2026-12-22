"""
Phase 2 Authentication and Security Test Suite.

Verifies:
1. Signup success
2. Duplicate email rejection
3. Password confirmation mismatch
4. Password hashing
5. Login success
6. Login failure
7. Logout
8. Anonymous access to protected route is rejected/redirected
9. Authenticated access succeeds
10. Invalid CSRF fails
11. Login rate limit triggers correctly
12. Inactive user cannot authenticate
"""

import re
import pytest

from webapp import create_app, db, limiter
from webapp.models.user import User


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
    """Helper to fetch a GET form and extract the rendered CSRF token."""
    response = client.get(url)
    assert response.status_code == 200, f"GET {url} failed with {response.status_code}"
    html = response.get_data(as_text=True)
    match = re.search(r'name="csrf_token" [^>]*value="([^"]+)"', html)
    if not match:
        match = re.search(r'value="([^"]+)" [^>]*name="csrf_token"', html)
    assert match, f"Could not find CSRF token in HTML response for {url}"
    return match.group(1)


def test_signup_success(app, client):
    """1. Test that user registration succeeds and redirects to login."""
    token = get_csrf_token(client, "/auth/signup")
    response = client.post(
        "/auth/signup",
        data={
            "csrf_token": token,
            "name": "Dr. Clara Oswald",
            "email": "CLARA.oswald@hospital.org",  # check case normalization
            "password": "SecurePassword123!",
            "password_confirm": "SecurePassword123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 302
    assert "/auth/login" in response.headers.get("Location", "")

    with app.app_context():
        user = User.query.filter_by(email="clara.oswald@hospital.org").first()
        assert user is not None
        assert user.name == "Dr. Clara Oswald"
        assert user.email == "clara.oswald@hospital.org"
        assert user.check_password("SecurePassword123!") is True


def test_duplicate_email_rejection(app, client):
    """2. Test that registering with an already existing email is rejected."""
    with app.app_context():
        user = User(
            name="Existing Doctor",
            email="existing@clinic.org",
            password="InitialPassword123!",
        )
        db.session.add(user)
        db.session.commit()

    token = get_csrf_token(client, "/auth/signup")
    response = client.post(
        "/auth/signup",
        data={
            "csrf_token": token,
            "name": "Impostor Doctor",
            "email": "EXISTING@CLINIC.ORG",
            "password": "NewPassword123!",
            "password_confirm": "NewPassword123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 400

    with app.app_context():
        count = User.query.filter_by(email="existing@clinic.org").count()
        assert count == 1


def test_password_confirmation_mismatch(app, client):
    """3. Test that signup fails when password and confirmation do not match."""
    token = get_csrf_token(client, "/auth/signup")
    response = client.post(
        "/auth/signup",
        data={
            "csrf_token": token,
            "name": "Dr. Mismatch",
            "email": "mismatch@clinic.org",
            "password": "Password123!",
            "password_confirm": "DifferentPassword456!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 400

    with app.app_context():
        user = User.query.filter_by(email="mismatch@clinic.org").first()
        assert user is None


def test_password_hashing(app):
    """4. Test that passwords are never stored in plaintext and use cryptographic hashing."""
    with app.app_context():
        raw_password = "SuperSecretHospitalPass1!"
        user = User(
            name="Dr. Hashing",
            email="hashing@hospital.org",
            password=raw_password,
        )
        db.session.add(user)
        db.session.commit()

        assert user.password_hash != raw_password
        assert user.password_hash.startswith("pbkdf2:sha256")
        assert user.check_password(raw_password) is True
        assert user.check_password("WrongPassword123!") is False


def test_login_success(app, client):
    """5. Test that authenticating with valid credentials establishes a session."""
    with app.app_context():
        user = User(
            name="Dr. Gregory House",
            email="house@diagnostics.org",
            password="DiagnosticPassword123!",
        )
        db.session.add(user)
        db.session.commit()

    token = get_csrf_token(client, "/auth/login")
    response = client.post(
        "/auth/login",
        data={
            "csrf_token": token,
            "email": "HOUSE@DIAGNOSTICS.ORG",
            "password": "DiagnosticPassword123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 302

    # Verify protected status endpoint responds with authenticated session info
    status_response = client.get("/auth/status")
    assert status_response.status_code == 200
    json_data = status_response.get_json()
    assert json_data["authenticated"] is True
    assert json_data["email"] == "house@diagnostics.org"

    with app.app_context():
        updated_user = User.query.filter_by(email="house@diagnostics.org").first()
        assert updated_user.last_login_at is not None


def test_login_failure(app, client):
    """6. Test that authenticating with invalid credentials returns 401 and rejects session."""
    with app.app_context():
        user = User(
            name="Dr. Valid",
            email="valid@hospital.org",
            password="CorrectPassword123!",
        )
        db.session.add(user)
        db.session.commit()

    token = get_csrf_token(client, "/auth/login")
    response = client.post(
        "/auth/login",
        data={
            "csrf_token": token,
            "email": "valid@hospital.org",
            "password": "WrongPassword!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 401

    # Protected endpoint must remain inaccessible
    status_response = client.get("/auth/status")
    assert status_response.status_code == 302


def test_logout(app, client):
    """7. Test that logging out destroys the authenticated session."""
    with app.app_context():
        user = User(
            name="Dr. Logout",
            email="logout@hospital.org",
            password="Password123!",
        )
        db.session.add(user)
        db.session.commit()

    # Log in
    token = get_csrf_token(client, "/auth/login")
    client.post(
        "/auth/login",
        data={"csrf_token": token, "email": "logout@hospital.org", "password": "Password123!"},
    )

    # Verify logged in
    status_1 = client.get("/auth/status")
    assert status_1.status_code == 200

    # Log out
    logout_response = client.get("/auth/logout", follow_redirects=False)
    assert logout_response.status_code == 302
    assert "/auth/login" in logout_response.headers.get("Location", "")

    # Verify session is terminated
    status_2 = client.get("/auth/status")
    assert status_2.status_code == 302


def test_anonymous_access_to_protected_route_rejected(app, client):
    """8. Test that anonymous requests to @login_required routes redirect to login."""
    response = client.get("/auth/status", follow_redirects=False)
    assert response.status_code == 302
    assert "/auth/login" in response.headers.get("Location", "")


def test_authenticated_access_succeeds(app, client):
    """9. Test that authenticated requests to @login_required routes succeed."""
    with app.app_context():
        user = User(
            name="Dr. James Wilson",
            email="wilson@oncology.org",
            password="WilsonPassword123!",
        )
        db.session.add(user)
        db.session.commit()

    token = get_csrf_token(client, "/auth/login")
    client.post(
        "/auth/login",
        data={"csrf_token": token, "email": "wilson@oncology.org", "password": "WilsonPassword123!"},
    )

    response = client.get("/auth/status")
    assert response.status_code == 200
    data = response.get_json()
    assert data["authenticated"] is True
    assert data["name"] == "Dr. James Wilson"
    assert data["email"] == "wilson@oncology.org"


def test_invalid_csrf_fails(app, client):
    """10. Test that POST requests without valid CSRF tokens fail with HTTP 400."""
    # Attempt signup without CSRF token
    response_signup = client.post(
        "/auth/signup",
        data={
            "name": "Dr. NoCSRF",
            "email": "nocsrf@clinic.org",
            "password": "Password123!",
            "password_confirm": "Password123!",
        },
    )
    assert response_signup.status_code == 400

    # Attempt login with forged/invalid CSRF token
    response_login = client.post(
        "/auth/login",
        data={
            "csrf_token": "forged_malicious_token_12345",
            "email": "nocsrf@clinic.org",
            "password": "Password123!",
        },
    )
    assert response_login.status_code == 400


def test_login_rate_limit_triggers_correctly(app, client):
    """11. Test that exceeding 5 login attempts per minute triggers HTTP 429."""
    limiter.reset()

    # Execute 5 failed login attempts
    for attempt in range(5):
        token = get_csrf_token(client, "/auth/login")
        res = client.post(
            "/auth/login",
            data={
                "csrf_token": token,
                "email": "ratelimit@clinic.org",
                "password": f"WrongAttempt{attempt}",
            },
        )
        assert res.status_code == 401, f"Attempt {attempt + 1} expected 401, got {res.status_code}"

    # 6th attempt within the same minute window must be blocked with HTTP 429
    token = get_csrf_token(client, "/auth/login")
    res_blocked = client.post(
        "/auth/login",
        data={
            "csrf_token": token,
            "email": "ratelimit@clinic.org",
            "password": "WrongAttemptBlocked",
        },
    )
    assert res_blocked.status_code == 429, f"Expected 429 Too Many Requests, got {res_blocked.status_code}"


def test_inactive_user_cannot_authenticate(app, client):
    """12. Test that inactive accounts (is_active=False) cannot establish a session."""
    with app.app_context():
        user = User(
            name="Deactivated Doctor",
            email="deactivated@hospital.org",
            password="ValidPassword123!",
        )
        user.is_active = False
        db.session.add(user)
        db.session.commit()

    token = get_csrf_token(client, "/auth/login")
    response = client.post(
        "/auth/login",
        data={
            "csrf_token": token,
            "email": "deactivated@hospital.org",
            "password": "ValidPassword123!",
        },
        follow_redirects=False,
    )
    assert response.status_code == 403

    # Ensure no session was granted
    status_res = client.get("/auth/status")
    assert status_res.status_code == 302
