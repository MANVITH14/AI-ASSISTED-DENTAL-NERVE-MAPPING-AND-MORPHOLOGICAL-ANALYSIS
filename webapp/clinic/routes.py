"""
Clinic Management route handlers for Doctor Roster, Provisioning, Activation, and Audit Trail.
"""

from datetime import datetime
from flask import flash, redirect, render_template, request, url_for
from flask_login import current_user

from webapp import db
from webapp.audit import AuditAction, log_event
from webapp.auth.decorators import active_clinic_required, role_required
from webapp.clinic import clinic_bp
from webapp.clinic.forms import DoctorCreateForm
from webapp.models.audit_log import AuditLog
from webapp.models.user import User


@clinic_bp.route("/doctors", methods=["GET"])
@role_required(User.ROLE_CLINIC_OWNER)
@active_clinic_required
def doctors():
    """Display practitioner roster belonging strictly to the authenticated Clinic Owner's clinic."""
    doctors_list = (
        User.query.filter_by(
            clinic_id=current_user.clinic_id,
            role=User.ROLE_DOCTOR,
        )
        .order_by(User.created_at.desc())
        .all()
    )
    return render_template(
        "clinic/doctors.html",
        doctors=doctors_list,
        clinic=current_user.clinic,
    )


@clinic_bp.route("/doctors/new", methods=["GET", "POST"])
@role_required(User.ROLE_CLINIC_OWNER)
@active_clinic_required
def new_doctor():
    """Provision a new doctor account strictly scoped to the owner's clinic."""
    form = DoctorCreateForm()
    if form.validate_on_submit():
        email = form.email.data.strip().lower()

        # Reject duplicate emails
        if User.query.filter_by(email=email).first():
            flash("A user account with this email address already exists.", "warning")
            return render_template("clinic/new_doctor.html", form=form), 400

        try:
            doctor = User(
                clinic_id=current_user.clinic_id,  # Injected server-side from session
                role=User.ROLE_DOCTOR,
                name=form.name.data.strip(),
                email=email,
                password=form.password.data,
                specialty=form.specialty.data.strip() if form.specialty.data else None,
                license_number=(
                    form.license_number.data.strip() if form.license_number.data else None
                ),
                is_active=True,
            )
            db.session.add(doctor)
            db.session.commit()

            # Record audit event for doctor creation
            log_event(
                AuditAction.DOCTOR_CREATED,
                user=current_user,
                clinic_id=current_user.clinic_id,
                resource_type="user",
                resource_id=doctor.id,
                metadata={"doctor_name": doctor.name, "doctor_email": doctor.email},
            )

            flash(f"Doctor account for {doctor.name} created successfully.", "success")
            return redirect(url_for("clinic.doctors"))

        except Exception:
            db.session.rollback()
            flash("An error occurred while creating the doctor account. Please try again.", "danger")
            return render_template("clinic/new_doctor.html", form=form), 500

    status_code = 400 if request.method == "POST" and form.errors else 200
    return render_template("clinic/new_doctor.html", form=form), status_code


@clinic_bp.route("/doctors/<doctor_id>/toggle", methods=["POST"])
@role_required(User.ROLE_CLINIC_OWNER)
@active_clinic_required
def toggle_doctor(doctor_id: str):
    """Toggle practitioner activation status without physical deletion."""
    doctor = User.query.filter_by(
        id=doctor_id,
        clinic_id=current_user.clinic_id,
        role=User.ROLE_DOCTOR,
    ).first_or_404()

    doctor.is_active = not doctor.is_active
    db.session.commit()

    # Record audit event for doctor activation / deactivation
    action = AuditAction.DOCTOR_ACTIVATED if doctor.is_active else AuditAction.DOCTOR_DEACTIVATED
    log_event(
        action,
        user=current_user,
        clinic_id=current_user.clinic_id,
        resource_type="user",
        resource_id=doctor.id,
        metadata={"doctor_name": doctor.name, "is_active": doctor.is_active},
    )

    status_str = "activated" if doctor.is_active else "deactivated"
    flash(f"Doctor {doctor.name} account has been {status_str}.", "info")
    return redirect(url_for("clinic.doctors"))


@clinic_bp.route("/audit", methods=["GET"])
@role_required(User.ROLE_CLINIC_OWNER)
@active_clinic_required
def audit_trail():
    """Display immutable clinical audit log for the owner's clinic with server-side pagination and filters."""
    page = request.args.get("page", 1, type=int)
    doctor_filter = request.args.get("doctor_id", "").strip()
    action_filter = request.args.get("action", "").strip()
    start_date_str = request.args.get("start_date", "").strip()
    end_date_str = request.args.get("end_date", "").strip()

    # Query strictly scoped to current_user.clinic_id
    query = AuditLog.query.filter(AuditLog.clinic_id == current_user.clinic_id)

    # Validate and apply doctor filter
    if doctor_filter:
        doc = User.query.filter_by(
            id=doctor_filter,
            clinic_id=current_user.clinic_id,
        ).first()
        if doc:
            query = query.filter(AuditLog.user_id == doctor_filter)
        else:
            doctor_filter = ""

    # Validate and apply action filter
    if action_filter and action_filter in AuditAction.ALL_ACTIONS:
        query = query.filter(AuditLog.action == action_filter)
    else:
        action_filter = ""

    # Date range filters
    if start_date_str:
        try:
            start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
            query = query.filter(AuditLog.timestamp >= start_date)
        except ValueError:
            start_date_str = ""

    if end_date_str:
        try:
            end_date = datetime.strptime(end_date_str, "%Y-%m-%d").replace(
                hour=23, minute=59, second=59, microsecond=999999
            )
            query = query.filter(AuditLog.timestamp <= end_date)
        except ValueError:
            end_date_str = ""

    # Order newest first and paginate (20 per page)
    pagination = query.order_by(AuditLog.timestamp.desc()).paginate(
        page=page, per_page=20, error_out=False
    )

    # Fetch clinic doctors for the filter dropdown
    clinic_doctors = (
        User.query.filter_by(
            clinic_id=current_user.clinic_id,
        )
        .order_by(User.name.asc())
        .all()
    )

    return render_template(
        "clinic/audit.html",
        pagination=pagination,
        logs=pagination.items,
        clinic_doctors=clinic_doctors,
        actions=sorted(AuditAction.ALL_ACTIONS),
        doctor_filter=doctor_filter,
        action_filter=action_filter,
        start_date=start_date_str,
        end_date=end_date_str,
        clinic=current_user.clinic,
    )
