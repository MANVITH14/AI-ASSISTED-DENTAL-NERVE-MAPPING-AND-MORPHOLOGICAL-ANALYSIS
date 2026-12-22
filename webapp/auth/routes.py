"""
Authentication route handlers for Clinic Registration, User Signup, Login, Logout, and Session Status.
"""

from datetime import datetime
from urllib.parse import urlparse, urljoin
from flask import abort, flash, jsonify, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from webapp import db, limiter
from webapp.audit import AuditAction, log_event
from webapp.auth import auth_bp
from webapp.auth.forms import ClinicRegistrationForm, LoginForm, SignupForm
from webapp.models.clinic import Clinic
from webapp.models.user import User


def is_safe_redirect_url(target: str) -> bool:
    """Validate that target URL is a safe local relative path.

    Rejects:
    - Protocol-relative URLs (e.g. //evil.example)
    - Backslash obfuscations (e.g. /\\evil.example)
    - Absolute external URLs (e.g. https://evil.example, http://evil.example)
    - URI schemes like javascript:, data:, vbscript:
    - Empty or malformed targets
    """
    if not target or not isinstance(target, str):
        return False

    target_clean = target.strip()
    if not target_clean:
        return False

    # Must start with a single forward slash; reject double-slash or backslash
    if not target_clean.startswith("/") or target_clean.startswith("//") or target_clean.startswith("/\\"):
        return False

    try:
        ref_url = urlparse(request.host_url)
        test_url = urlparse(urljoin(request.host_url, target_clean))
        # Ensure scheme matches standard web schemes and netloc strictly matches host
        return test_url.scheme in ("http", "https") and ref_url.netloc == test_url.netloc
    except Exception:
        return False


@auth_bp.route("/signup", methods=["GET", "POST"])
def signup():
    """Handle new user registration (legacy/test support)."""
    if current_user.is_authenticated:
        return redirect(url_for("auth.status"))

    form = SignupForm()
    if form.validate_on_submit():
        email = form.email.data.strip().lower()

        # Reject duplicate email registrations safely without detailed enumeration
        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash(
                "Unable to complete registration with this email address. "
                "If you already have an account, please sign in.",
                "warning",
            )
            return render_template("auth/signup.html", form=form), 400

        user = User(
            name=form.name.data.strip(),
            email=email,
            password=form.password.data,
        )
        db.session.add(user)
        db.session.commit()

        flash("Registration successful. Please sign in with your credentials.", "success")
        return redirect(url_for("auth.login"))

    # Return 400 on invalid form submissions during POST for automated test clarity
    status_code = 400 if request.method == "POST" and form.errors else 200
    return render_template("auth/signup.html", form=form), status_code


@auth_bp.route("/register-clinic", methods=["GET", "POST"])
def register_clinic():
    """Handle new Hospital / Clinic organization onboarding and Owner creation."""
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    form = ClinicRegistrationForm()
    if form.validate_on_submit():
        clinic_email = form.clinic_email.data.strip().lower()
        owner_email = form.owner_email.data.strip().lower()

        # Check duplicate clinic email
        if Clinic.query.filter_by(email=clinic_email).first():
            flash(
                "Unable to complete registration. A clinic with this email address already exists.",
                "warning",
            )
            return render_template("auth/register_clinic.html", form=form), 400

        # Check duplicate owner email
        if User.query.filter_by(email=owner_email).first():
            flash(
                "Unable to complete registration. An account with this email address already exists.",
                "warning",
            )
            return render_template("auth/register_clinic.html", form=form), 400

        # Atomic transaction creating Clinic and CLINIC_OWNER
        try:
            clinic = Clinic(
                name=form.clinic_name.data.strip(),
                email=clinic_email,
                phone=form.clinic_phone.data.strip() if form.clinic_phone.data else None,
                address=form.clinic_address.data.strip() if form.clinic_address.data else None,
                license_number=(
                    form.clinic_license_number.data.strip()
                    if form.clinic_license_number.data
                    else None
                ),
                is_active=True,
            )
            db.session.add(clinic)
            db.session.flush()

            owner = User(
                clinic_id=clinic.id,
                role=User.ROLE_CLINIC_OWNER,
                name=form.owner_name.data.strip(),
                email=owner_email,
                password=form.password.data,
                is_active=True,
            )
            db.session.add(owner)
            db.session.commit()

            # Record audit event for clinic creation
            log_event(
                AuditAction.CLINIC_CREATED,
                user=owner,
                clinic_id=clinic.id,
                resource_type="clinic",
                resource_id=clinic.id,
                metadata={"clinic_name": clinic.name},
            )

            flash(
                f"Hospital/Clinic '{clinic.name}' registered successfully. "
                "Please sign in with your clinic owner credentials.",
                "success",
            )
            return redirect(url_for("auth.login"))

        except Exception:
            db.session.rollback()
            flash("An unexpected error occurred during registration. Please try again.", "danger")
            return render_template("auth/register_clinic.html", form=form), 500

    status_code = 400 if request.method == "POST" and form.errors else 200
    return render_template("auth/register_clinic.html", form=form), status_code


@auth_bp.route("/login", methods=["GET", "POST"])
@limiter.limit("5 per minute", methods=["POST"])
def login():
    """Handle user authentication with rate-limiting, active clinic verification, and role dispatch."""
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    form = LoginForm()
    if form.validate_on_submit():
        email = form.email.data.strip().lower()
        user = User.query.filter_by(email=email).first()

        # Generic authentication failure message prevents user/role enumeration
        if user is None or not user.check_password(form.password.data):
            log_event(
                AuditAction.AUTH_LOGIN_FAILURE,
                metadata={"attempted_email": email},
            )
            flash("Invalid email or password.", "danger")
            return render_template("auth/login.html", form=form), 401

        # Check practitioner account activation status
        if not user.is_active:
            log_event(
                AuditAction.AUTH_LOGIN_FAILURE,
                user=user,
                metadata={"reason": "inactive_account"},
            )
            flash("Account is inactive. Please contact system administration.", "warning")
            return render_template("auth/login.html", form=form), 403

        # Check tenant organization activation status
        if user.clinic and not user.clinic.is_active:
            log_event(
                AuditAction.AUTH_LOGIN_FAILURE,
                user=user,
                metadata={"reason": "inactive_clinic"},
            )
            flash("Clinic organization is inactive. Please contact administration.", "warning")
            return render_template("auth/login.html", form=form), 403

        # Update last login timestamp
        user.last_login_at = datetime.utcnow()
        db.session.commit()

        # Establish authenticated session
        login_user(user, remember=form.remember_me.data)

        # Audit successful authentication
        log_event(
            AuditAction.AUTH_LOGIN_SUCCESS,
            user=user,
        )

        # Validate next_page parameter to prevent open redirects (SEC-01)
        next_page = request.args.get("next")
        if not is_safe_redirect_url(next_page):
            next_page = url_for("main.dashboard")

        flash(f"Welcome back, {user.name}!", "info")
        return redirect(next_page)

    status_code = 401 if request.method == "POST" and form.errors else 200
    return render_template("auth/login.html", form=form), status_code


@auth_bp.route("/logout", methods=["GET", "POST"])
@login_required
def logout():
    """Terminate the authenticated user session."""
    log_event(
        AuditAction.AUTH_LOGOUT,
        user=current_user,
    )
    logout_user()
    flash("You have been signed out successfully.", "info")
    return redirect(url_for("auth.login"))


@auth_bp.route("/status", methods=["GET"])
@login_required
def status():
    """Protected endpoint confirming authenticated session identity, role, and tenant."""
    if not current_user.is_active or (current_user.clinic and not current_user.clinic.is_active):
        abort(403)

    return jsonify({
        "authenticated": True,
        "user_id": current_user.id,
        "clinic_id": current_user.clinic_id,
        "role": current_user.role,
        "email": current_user.email,
        "name": current_user.name,
    }), 200
