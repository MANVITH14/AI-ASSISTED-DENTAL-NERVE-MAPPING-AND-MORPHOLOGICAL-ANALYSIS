"""
Health Check and Monitoring Endpoints for Liveness and Readiness Probes.
"""

import logging
from pathlib import Path
from flask import current_app, jsonify
from sqlalchemy import text

from webapp import db
from webapp.health import health_bp

logger = logging.getLogger("health")


@health_bp.route("/live", methods=["GET"])
def liveness():
    """Liveness probe verifying that the application web server process is responsive.

    Does not perform I/O or connect to external resources.
    """
    return jsonify({"status": "alive"}), 200


@health_bp.route("/ready", methods=["GET"])
def readiness():
    """Readiness probe verifying essential service dependencies (database and storage).

    Never discloses credentials, internal paths, or confidential error details to clients.
    """
    details = {}
    all_ready = True

    # 1. Verify Database Connectivity
    try:
        db.session.execute(text("SELECT 1"))
        details["database"] = "connected"
    except Exception as exc:
        logger.error("Readiness check: database unreachable: %s", exc)
        details["database"] = "unreachable"
        all_ready = False

    # 2. Verify Artifact Storage Accessibility
    try:
        analyses_folder = current_app.config.get("ANALYSES_FOLDER")
        if analyses_folder and Path(analyses_folder).exists():
            details["storage"] = "accessible"
        else:
            details["storage"] = "inaccessible"
            all_ready = False
    except Exception as exc:
        logger.error("Readiness check: storage inaccessible: %s", exc)
        details["storage"] = "inaccessible"
        all_ready = False

    # 3. Optional Redis Check (when Redis URI is explicitly configured in production)
    storage_uri = current_app.config.get("RATELIMIT_STORAGE_URI", "")
    if storage_uri.startswith("redis://") or storage_uri.startswith("rediss://"):
        try:
            import redis
            r = redis.from_url(storage_uri, socket_timeout=2)
            r.ping()
            details["cache"] = "connected"
        except Exception as exc:
            logger.warning("Readiness check: redis unavailable: %s", exc)
            details["cache"] = "degraded"

    status_code = 200 if all_ready else 503
    return jsonify({
        "status": "ready" if all_ready else "unready",
        "checks": details,
    }), status_code
