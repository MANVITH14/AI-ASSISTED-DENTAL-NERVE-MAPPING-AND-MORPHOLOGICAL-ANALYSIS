"""
Main route handlers for dashboard, history, and user profile views with role and tenant awareness.
"""

from datetime import datetime
from flask import render_template, request
from flask_login import current_user, login_required
from sqlalchemy import or_

from webapp import db
from webapp.auth.decorators import active_clinic_required
from webapp.main import main_bp
from webapp.models.analysis import Analysis
from webapp.models.user import User


@main_bp.route("/")
@main_bp.route("/dashboard")
@login_required
@active_clinic_required
def dashboard():
    """Main clinical dashboard displaying genuine user/clinic statistics and recent activity."""
    today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)

    if current_user.is_clinic_owner:
        # Clinic-wide metrics for Clinic Owner strictly scoped to current_user.clinic_id
        total_count = Analysis.query.filter_by(clinic_id=current_user.clinic_id).count()
        today_count = Analysis.query.filter(
            Analysis.clinic_id == current_user.clinic_id,
            Analysis.created_at >= today_start,
        ).count()
        completed_count = Analysis.query.filter_by(
            clinic_id=current_user.clinic_id, status=Analysis.STATUS_COMPLETED
        ).count()
        failed_count = Analysis.query.filter_by(
            clinic_id=current_user.clinic_id, status=Analysis.STATUS_FAILED
        ).count()
        total_doctors = User.query.filter_by(
            clinic_id=current_user.clinic_id, role=User.ROLE_DOCTOR
        ).count()
        active_doctors = User.query.filter_by(
            clinic_id=current_user.clinic_id, role=User.ROLE_DOCTOR, is_active=True
        ).count()
        latest_analysis = (
            Analysis.query.filter_by(clinic_id=current_user.clinic_id)
            .order_by(Analysis.created_at.desc())
            .first()
        )
        recent_analyses = (
            Analysis.query.filter_by(clinic_id=current_user.clinic_id)
            .order_by(Analysis.created_at.desc())
            .limit(5)
            .all()
        )
    else:
        # Practitioner personal metrics for Doctor strictly scoped to clinic_id AND user_id
        total_count = Analysis.query.filter_by(
            clinic_id=current_user.clinic_id, user_id=current_user.id
        ).count()
        today_count = Analysis.query.filter(
            Analysis.clinic_id == current_user.clinic_id,
            Analysis.user_id == current_user.id,
            Analysis.created_at >= today_start,
        ).count()
        completed_count = Analysis.query.filter_by(
            clinic_id=current_user.clinic_id,
            user_id=current_user.id,
            status=Analysis.STATUS_COMPLETED,
        ).count()
        failed_count = Analysis.query.filter_by(
            clinic_id=current_user.clinic_id,
            user_id=current_user.id,
            status=Analysis.STATUS_FAILED,
        ).count()
        total_doctors = 0
        active_doctors = 0
        latest_analysis = (
            Analysis.query.filter_by(
                clinic_id=current_user.clinic_id, user_id=current_user.id
            )
            .order_by(Analysis.created_at.desc())
            .first()
        )
        recent_analyses = (
            Analysis.query.filter_by(
                clinic_id=current_user.clinic_id, user_id=current_user.id
            )
            .order_by(Analysis.created_at.desc())
            .limit(5)
            .all()
        )

    return render_template(
        "dashboard.html",
        total_count=total_count,
        today_count=today_count,
        completed_count=completed_count,
        failed_count=failed_count,
        total_doctors=total_doctors,
        active_doctors=active_doctors,
        latest_analysis=latest_analysis,
        recent_analyses=recent_analyses,
        clinic=current_user.clinic,
    )


@main_bp.route("/profile")
@login_required
@active_clinic_required
def profile():
    """Display authenticated user account details."""
    total_analyses = Analysis.query.filter_by(
        clinic_id=current_user.clinic_id, user_id=current_user.id
    ).count()
    return render_template("profile.html", total_analyses=total_analyses)


@main_bp.route("/history", methods=["GET"])
@login_required
@active_clinic_required
def history():
    """Display role-aware analysis history with safe server-side filtering and pagination."""
    page = request.args.get("page", 1, type=int)
    if page < 1:
        page = 1

    # Base tenant and role query isolation
    if current_user.is_clinic_owner:
        query = Analysis.query.filter(Analysis.clinic_id == current_user.clinic_id)
    else:
        query = Analysis.query.filter(
            Analysis.clinic_id == current_user.clinic_id,
            Analysis.user_id == current_user.id,
        )

    # 1. Status Filter
    status_filter = request.args.get("status", "").strip().upper()
    valid_statuses = {
        Analysis.STATUS_COMPLETED,
        Analysis.STATUS_PROCESSING,
        Analysis.STATUS_FAILED,
        Analysis.STATUS_QUEUED,
    }
    if status_filter in valid_statuses:
        query = query.filter(Analysis.status == status_filter)
    else:
        status_filter = "ALL"

    # 2. Doctor Filter (Owner only)
    doctor_filter = request.args.get("doctor_id", "").strip()
    if current_user.is_clinic_owner and doctor_filter:
        # Validate doctor belongs to the owner's clinic before applying filter
        doc_exists = User.query.filter_by(
            id=doctor_filter,
            clinic_id=current_user.clinic_id,
            role=User.ROLE_DOCTOR,
        ).first()
        if doc_exists:
            query = query.filter(Analysis.user_id == doctor_filter)
        else:
            doctor_filter = ""

    # 3. Date Range Filter
    start_date_str = request.args.get("start_date", "").strip()
    end_date_str = request.args.get("end_date", "").strip()
    if start_date_str:
        try:
            start_dt = datetime.strptime(start_date_str, "%Y-%m-%d")
            query = query.filter(Analysis.created_at >= start_dt)
        except ValueError:
            start_date_str = ""
    if end_date_str:
        try:
            end_dt = datetime.strptime(end_date_str, "%Y-%m-%d").replace(
                hour=23, minute=59, second=59, microsecond=999999
            )
            query = query.filter(Analysis.created_at <= end_dt)
        except ValueError:
            end_date_str = ""

    # 4. Search Filter (Filename or Analysis ID)
    search_q = request.args.get("q", "").strip()
    if search_q:
        search_pattern = f"%{search_q}%"
        query = query.filter(
            or_(
                Analysis.original_filename.ilike(search_pattern),
                Analysis.id.ilike(search_pattern),
            )
        )

    # Fetch clinic doctors list for Owner dropdown
    clinic_doctors = []
    if current_user.is_clinic_owner:
        clinic_doctors = (
            User.query.filter_by(
                clinic_id=current_user.clinic_id,
                role=User.ROLE_DOCTOR,
            )
            .order_by(User.name.asc())
            .all()
        )

    # Server-side pagination with bound parameters
    pagination = query.order_by(Analysis.created_at.desc()).paginate(
        page=page, per_page=20, error_out=False
    )

    return render_template(
        "history.html",
        pagination=pagination,
        analyses=pagination.items,
        status_filter=status_filter,
        doctor_filter=doctor_filter,
        start_date=start_date_str,
        end_date=end_date_str,
        search_q=search_q,
        clinic_doctors=clinic_doctors,
    )
