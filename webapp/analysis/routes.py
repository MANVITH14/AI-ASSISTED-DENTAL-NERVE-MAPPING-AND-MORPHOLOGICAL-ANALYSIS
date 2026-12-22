"""
Analysis route handlers with Multi-Tenant Scoping, Role-Based Access Control, and Audit Logging.
"""

import logging
from pathlib import Path
from uuid import uuid4

import cv2
from flask import (
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from dental_nerve_mapping.pipeline.analyzer import DentalAnalyzer
from webapp import db
from webapp.analysis import analysis_bp
from webapp.analysis.forms import AnalysisUploadForm
from webapp.audit import AuditAction, log_event
from webapp.auth.decorators import role_required
from webapp.config import ALLOWED_EXTENSIONS, BASE_DIR, MODEL_PATH
from webapp.models.analysis import Analysis
from webapp.models.result import AnalysisResult
from webapp.models.user import User

logger = logging.getLogger("webapp.analysis")

# Global cached analyzer instance
_analyzer = None


def get_analyzer() -> DentalAnalyzer:
    """Lazy initializer for singleton DentalAnalyzer instance."""
    global _analyzer
    if _analyzer is None:
        _analyzer = DentalAnalyzer(str(MODEL_PATH))
    return _analyzer


def _is_safe_image_extension(filename: str) -> bool:
    """Validate file extension against whitelist."""
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def get_authorized_analysis(analysis_id: str) -> Analysis:
    """Retrieve an Analysis record enforcing strict tenant-scoped and role-based isolation.

    Rules:
    - Inactive users and inactive clinics are immediately rejected with HTTP 403.
    - Clinic Owner: may access any Analysis in their own clinic (analysis.clinic_id == current_user.clinic_id).
    - Doctor: may access only their own Analyses in their clinic (analysis.clinic_id == current_user.clinic_id and analysis.user_id == current_user.id).
    - Cross-tenant or unauthorized accesses return non-disclosing HTTP 404.
    """
    if not current_user.is_authenticated or not current_user.is_active:
        abort(403)

    if not current_user.clinic or not current_user.clinic.is_active:
        abort(403)

    if current_user.is_clinic_owner:
        analysis = Analysis.query.filter_by(
            id=analysis_id,
            clinic_id=current_user.clinic_id,
        ).first_or_404()
    elif current_user.is_doctor:
        analysis = Analysis.query.filter_by(
            id=analysis_id,
            clinic_id=current_user.clinic_id,
            user_id=current_user.id,
        ).first_or_404()
    else:
        abort(403)

    return analysis


@analysis_bp.route("/new", methods=["GET", "POST"])
@role_required(User.ROLE_DOCTOR)
def new():
    """Handle new panoramic radiograph upload and run isolated analysis strictly for DOCTOR role."""
    form = AnalysisUploadForm()

    if request.method == "POST":
        file = request.files.get("image")
        if not file or not file.filename:
            flash("Please select a dental X-ray image to upload.", "danger")
            return render_template("analysis/upload.html", form=form), 400

        # Validate extension
        if not _is_safe_image_extension(file.filename):
            flash(
                "Unsupported file type. Only .jpg, .jpeg, and .png images are permitted.",
                "danger",
            )
            return render_template("analysis/upload.html", form=form), 400

        # Generate secure server-side identifiers
        analysis_id = uuid4().hex
        orig_name_safe = secure_filename(file.filename) or f"upload_{analysis_id[:8]}.png"
        ext = Path(orig_name_safe).suffix.lower()
        if not ext:
            ext = ".png"
        stored_filename = f"original{ext}"

        storage_dir_rel = f"output/analyses/{analysis_id}"
        storage_dir_abs = (BASE_DIR / storage_dir_rel).resolve()

        # Server-derived tenant and practitioner identity (Never client-supplied!)
        clinic_id = current_user.clinic_id
        user_id = current_user.id

        # 1. Create Analysis record in database with PROCESSING status
        analysis = Analysis(
            id=analysis_id,
            clinic_id=clinic_id,
            user_id=user_id,
            original_filename=orig_name_safe,
            stored_filename=stored_filename,
            storage_dir=storage_dir_rel,
            status=Analysis.STATUS_PROCESSING,
        )

        # Database consistency validation
        if not current_user.clinic or current_user.clinic_id != clinic_id or analysis.clinic_id != current_user.clinic_id:
            db.session.rollback()
            logger.error(f"Tenant mismatch detected during analysis initialization for user {user_id}")
            abort(400)

        db.session.add(analysis)
        db.session.commit()

        # Record audit events for analysis creation and pipeline start
        log_event(
            AuditAction.ANALYSIS_CREATED,
            user=current_user,
            clinic_id=clinic_id,
            resource_type="analysis",
            resource_id=analysis.id,
            metadata={"filename": orig_name_safe},
        )
        log_event(
            AuditAction.ANALYSIS_STARTED,
            user=current_user,
            clinic_id=clinic_id,
            resource_type="analysis",
            resource_id=analysis.id,
        )

        # 2. Create isolated directory on disk
        storage_dir_abs.mkdir(parents=True, exist_ok=True)
        image_path = storage_dir_abs / stored_filename
        file.save(str(image_path))

        # 3. Validate image decode integrity with OpenCV
        decoded = cv2.imread(str(image_path))
        if decoded is None:
            analysis.mark_failed("The uploaded file could not be decoded as a valid image.")
            db.session.commit()
            log_event(
                AuditAction.ANALYSIS_FAILED,
                user=current_user,
                clinic_id=clinic_id,
                resource_type="analysis",
                resource_id=analysis.id,
                metadata={"reason": "undecodable_image"},
            )
            flash(
                "The uploaded file is corrupt or not a decodable image. Please try another.",
                "danger",
            )
            return render_template("analysis/upload.html", form=form), 400

        # 4. Execute DentalAnalyzer pipeline in isolated directory
        try:
            from dental_nerve_mapping.report.csv_export import CsvExporter
            from dental_nerve_mapping.report.json_export import JsonExporter
            from dental_nerve_mapping.report.pdf_report import PdfReport
            from dental_nerve_mapping.report.report_builder import ReportBuilder

            analyzer = get_analyzer()
            pipeline_res = analyzer.analyze(str(image_path), output_dir=str(storage_dir_abs))

            # Export reports to the isolated directory
            pdf_path_abs = storage_dir_abs / "report.pdf"
            json_path_abs = storage_dir_abs / "report.json"
            csv_path_abs = storage_dir_abs / "report.csv"

            PdfReport().export(pipeline_res, str(pdf_path_abs))
            JsonExporter().export(pipeline_res, str(json_path_abs))
            CsvExporter().export(pipeline_res, str(csv_path_abs))

            # Build report dictionary for structured JSON fields
            report_dict = ReportBuilder().build(pipeline_res)

            # Quantitative distance measurements
            dist_val = None
            tooth_center_dist_val = None
            if pipeline_res.measurement_available and isinstance(pipeline_res.distance, dict):
                dist_val = pipeline_res.distance.get("distance_pixels")
                tooth_center_dist_val = pipeline_res.distance.get(
                    "tooth_centerline_distance_pixels"
                )

            tooth_detected = False
            if pipeline_res.tooth_mask is not None:
                tooth_detected = cv2.countNonZero(pipeline_res.tooth_mask) > 0

            # Consistency check before saving result
            if analysis.user.clinic_id != analysis.clinic_id:
                db.session.rollback()
                logger.error("Tenant mismatch detected before saving AnalysisResult")
                abort(400)

            # 5. Create AnalysisResult record with relative paths
            analysis_result = AnalysisResult(
                id=uuid4().hex,
                analysis_id=analysis.id,
                canal_detected=bool(pipeline_res.success),
                tooth_detected=bool(tooth_detected),
                measurement_available=bool(pipeline_res.measurement_available),
                distance_pixels=float(dist_val) if dist_val is not None else None,
                tooth_centerline_distance_pixels=(
                    float(tooth_center_dist_val)
                    if tooth_center_dist_val is not None
                    else None
                ),
                overlay_path=f"{storage_dir_rel}/clinical_overlay.png",
                canal_mask_path=f"{storage_dir_rel}/canal_mask.png",
                tooth_mask_path=f"{storage_dir_rel}/tooth_mask.png",
                centerline_path=f"{storage_dir_rel}/centerline.png",
                distance_path=(
                    f"{storage_dir_rel}/distance.png"
                    if pipeline_res.measurement_available
                    else None
                ),
                pdf_path=f"{storage_dir_rel}/report.pdf",
                json_path=f"{storage_dir_rel}/report.json",
                csv_path=f"{storage_dir_rel}/report.csv",
            )
            analysis_result.set_detection_summary(report_dict.get("detection_summary", {}))
            analysis_result.set_morphology(report_dict.get("morphology", []))
            analysis_result.set_clinical_summary(report_dict.get("clinical_summary", {}))

            db.session.add(analysis_result)
            analysis.mark_completed()
            db.session.commit()

            # Record audit event for completed analysis
            log_event(
                AuditAction.ANALYSIS_COMPLETED,
                user=current_user,
                clinic_id=clinic_id,
                resource_type="analysis",
                resource_id=analysis.id,
                metadata={"measurement_available": bool(pipeline_res.measurement_available)},
            )

            flash("Analysis completed successfully.", "success")
            return redirect(url_for("analysis.detail", analysis_id=analysis.id))

        except Exception as exc:
            logger.exception(f"Pipeline failure for analysis ID {analysis_id}: {exc}")
            db.session.rollback()
            # Fetch and mark failed cleanly
            failed_analysis = db.session.get(Analysis, analysis_id)
            if failed_analysis:
                failed_analysis.mark_failed("Internal processing failure during AI analysis.")
                db.session.commit()

            log_event(
                AuditAction.ANALYSIS_FAILED,
                user=current_user,
                clinic_id=clinic_id,
                resource_type="analysis",
                resource_id=analysis_id,
                metadata={"error": str(exc)[:200]},
            )

            flash(
                "An unexpected failure occurred while analyzing the image. "
                "Please try again or select a different X-ray.",
                "danger",
            )
            return render_template("analysis/upload.html", form=form), 500

    return render_template("analysis/upload.html", form=form)


@analysis_bp.route("/<analysis_id>", methods=["GET"])
@login_required
def detail(analysis_id: str):
    """Display the clinical AI analysis outcome and metrics with tenant and role authorization."""
    analysis = get_authorized_analysis(analysis_id)

    # Record audit event for analysis inspection
    log_event(
        AuditAction.ANALYSIS_VIEWED,
        user=current_user,
        clinic_id=current_user.clinic_id,
        resource_type="analysis",
        resource_id=analysis.id,
    )

    result = analysis.result
    morphology = (result.get_morphology() if result else []) or []
    detection_summary = (result.get_detection_summary() if result else {}) or {}
    clinical_summary = (result.get_clinical_summary() if result else {}) or {}

    return render_template(
        "analysis/detail.html",
        analysis=analysis,
        result=result,
        morphology=morphology,
        detection_summary=detection_summary,
        clinical_summary=clinical_summary,
    )


@analysis_bp.route("/<analysis_id>/download/<format>", methods=["GET"])
@login_required
def download(analysis_id: str, format: str):
    """Securely download clinical reports with tenant/role authorization and format validation."""
    analysis = get_authorized_analysis(analysis_id)

    allowed_formats = {
        "pdf": ("report.pdf", "application/pdf"),
        "json": ("report.json", "application/json"),
        "csv": ("report.csv", "text/csv"),
    }

    fmt = format.lower().strip()
    if fmt not in allowed_formats:
        abort(404)

    filename, mimetype = allowed_formats[fmt]
    storage_dir = (BASE_DIR / analysis.storage_dir).resolve()
    target_file = storage_dir / filename

    if not target_file.exists():
        abort(404)

    # Record audit event for report export
    log_event(
        AuditAction.REPORT_DOWNLOADED,
        user=current_user,
        clinic_id=current_user.clinic_id,
        resource_type="analysis",
        resource_id=analysis.id,
        metadata={"format": fmt},
    )

    return send_from_directory(
        str(storage_dir),
        filename,
        as_attachment=True,
        download_name=f"dental_analysis_{analysis.id[:8]}.{fmt}",
        mimetype=mimetype,
    )


@analysis_bp.route("/<analysis_id>/artifact/<path:filename>", methods=["GET"])
@login_required
def artifact(analysis_id: str, filename: str):
    """Securely serve isolated visual artifacts with tenant/role authorization and path validation."""
    analysis = get_authorized_analysis(analysis_id)

    # Reject path traversal characters
    if ".." in filename or "/" in filename or "\\" in filename:
        abort(404)

    allowed_artifacts = {
        "original.png",
        "original.jpg",
        "original.jpeg",
        "canal_mask.png",
        "tooth_mask.png",
        "centerline.png",
        "distance.png",
        "clinical_overlay.png",
        analysis.stored_filename,
    }

    if filename not in allowed_artifacts:
        abort(404)

    storage_dir = (BASE_DIR / analysis.storage_dir).resolve()
    target_file = storage_dir / filename

    if not target_file.exists():
        abort(404)

    # Record audit event for visual artifact access
    log_event(
        AuditAction.ARTIFACT_VIEWED,
        user=current_user,
        clinic_id=current_user.clinic_id,
        resource_type="analysis",
        resource_id=analysis.id,
        metadata={"artifact_name": filename},
    )

    return send_from_directory(str(storage_dir), filename)
