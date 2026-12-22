"""Phase 7F-2: Deterministic SQLite to PostgreSQL Migration Utility with Zero Data Loss.

Safely reads clinical data from SQLite source (in strict read-only mode)
and imports it into the target PostgreSQL database within a single atomic transaction.
Preserves all UUID primary keys, foreign keys, timestamps, password hashes,
JSON payloads, artifact paths, statuses, and audit records.
"""

import argparse
import logging
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import psycopg2
from psycopg2.extras import execute_batch, RealDictCursor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("migration")


def parse_datetime(val: Optional[str]) -> Optional[datetime]:
    """Parse SQLite ISO string datetime to Python datetime."""
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val
    # Handle ISO formats: '2026-08-26 09:40:22.054658', '2026-08-26T09:40:22'
    val_str = str(val).strip()
    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(val_str, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unable to parse datetime string: {val}")


def parse_bool(val: Any) -> bool:
    """Parse SQLite integer/boolean representation to Python boolean."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.lower() in ("true", "1", "t", "yes", "y")
    return bool(val)


def migrate_data(source_db_path: Path, target_pg_url: str, simulate_error: bool = False) -> Dict[str, Any]:
    """Execute the data migration from SQLite to PostgreSQL.

    Parameters
    ----------
    source_db_path : Path
        Path to the source SQLite database.
    target_pg_url : str
        PostgreSQL connection URL.
    simulate_error : bool, optional
        If True, injects an intentional error during transaction to test rollback.

    Returns
    -------
    dict
        Migration statistics and verification details.
    """
    if not source_db_path.exists():
        raise FileNotFoundError(f"Source database file {source_db_path} does not exist.")

    logger.info(f"Opening read-only SQLite source: {source_db_path.resolve()}")
    sqlite_uri = f"file:{source_db_path.resolve()}?mode=ro"
    src_conn = sqlite3.connect(sqlite_uri, uri=True)
    src_conn.row_factory = sqlite3.Row
    src_cur = src_conn.cursor()

    pg_dsn = target_pg_url.replace("postgresql+psycopg2://", "postgresql://")
    logger.info("Connecting to target PostgreSQL database...")
    tgt_conn = psycopg2.connect(pg_dsn)
    tgt_conn.autocommit = False
    tgt_cur = tgt_conn.cursor()

    stats = {
        "clinics": 0,
        "users": 0,
        "analyses": 0,
        "analysis_results": 0,
        "audit_logs": 0,
        "status": "IN_PROGRESS",
    }

    try:
        # Check target clean state for application tables
        logger.info("Checking target database tables...")
        for table in ["audit_logs", "analysis_results", "analyses", "users", "clinics"]:
            tgt_cur.execute(f"SELECT count(*) FROM {table}")
            cnt = tgt_cur.fetchone()[0]
            if cnt > 0:
                logger.warning(f"Target table '{table}' has {cnt} existing rows. Truncating for fresh dry-run import...")
                tgt_cur.execute(f"TRUNCATE TABLE {table} CASCADE")

        # ---------------------------------------------------------
        # 1. Migrate Clinics
        # ---------------------------------------------------------
        logger.info("Extracting clinics from SQLite...")
        src_cur.execute("""
            SELECT id, name, email, phone, address, license_number, is_active, created_at, updated_at
            FROM clinics
            ORDER BY created_at ASC
        """)
        clinic_rows = src_cur.fetchall()
        logger.info(f"Migrating {len(clinic_rows)} clinics...")

        clinic_insert_sql = """
            INSERT INTO clinics (id, name, email, phone, address, license_number, is_active, created_at, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        clinic_payload = [
            (
                row["id"],
                row["name"],
                row["email"],
                row["phone"],
                row["address"],
                row["license_number"],
                parse_bool(row["is_active"]),
                parse_datetime(row["created_at"]),
                parse_datetime(row["updated_at"]),
            )
            for row in clinic_rows
        ]
        execute_batch(tgt_cur, clinic_insert_sql, clinic_payload)
        stats["clinics"] = len(clinic_payload)

        # ---------------------------------------------------------
        # 2. Migrate Users
        # ---------------------------------------------------------
        logger.info("Extracting users from SQLite...")
        src_cur.execute("""
            SELECT id, clinic_id, role, name, email, password_hash, specialty, license_number, created_at, last_login_at, is_active
            FROM users
            ORDER BY created_at ASC
        """)
        user_rows = src_cur.fetchall()
        logger.info(f"Migrating {len(user_rows)} users...")

        user_insert_sql = """
            INSERT INTO users (id, clinic_id, role, name, email, password_hash, specialty, license_number, created_at, last_login_at, is_active)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        user_payload = [
            (
                row["id"],
                row["clinic_id"],
                row["role"],
                row["name"],
                row["email"],
                row["password_hash"],  # exact hash preservation
                row["specialty"],
                row["license_number"],
                parse_datetime(row["created_at"]),
                parse_datetime(row["last_login_at"]),
                parse_bool(row["is_active"]),
            )
            for row in user_rows
        ]
        execute_batch(tgt_cur, user_insert_sql, user_payload)
        stats["users"] = len(user_payload)

        # ---------------------------------------------------------
        # 3. Migrate Analyses
        # ---------------------------------------------------------
        logger.info("Extracting analyses from SQLite...")
        src_cur.execute("""
            SELECT id, clinic_id, user_id, original_filename, stored_filename, storage_dir, status, created_at, completed_at, error_message
            FROM analyses
            ORDER BY created_at ASC
        """)
        analysis_rows = src_cur.fetchall()
        logger.info(f"Migrating {len(analysis_rows)} analyses...")

        analysis_insert_sql = """
            INSERT INTO analyses (id, clinic_id, user_id, original_filename, stored_filename, storage_dir, status, created_at, completed_at, error_message)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        analysis_payload = [
            (
                row["id"],
                row["clinic_id"],
                row["user_id"],
                row["original_filename"],
                row["stored_filename"],
                row["storage_dir"],
                row["status"],
                parse_datetime(row["created_at"]),
                parse_datetime(row["completed_at"]),
                row["error_message"],
            )
            for row in analysis_rows
        ]
        execute_batch(tgt_cur, analysis_insert_sql, analysis_payload)
        stats["analyses"] = len(analysis_payload)

        # ---------------------------------------------------------
        # 4. Migrate Analysis Results
        # ---------------------------------------------------------
        logger.info("Extracting analysis_results from SQLite...")
        src_cur.execute("""
            SELECT id, analysis_id, canal_detected, tooth_detected, measurement_available,
                   distance_pixels, tooth_centerline_distance_pixels, morphology_json,
                   detection_summary_json, clinical_summary_json, overlay_path,
                   canal_mask_path, tooth_mask_path, centerline_path, distance_path,
                   pdf_path, json_path, csv_path
            FROM analysis_results
        """)
        result_rows = src_cur.fetchall()
        logger.info(f"Migrating {len(result_rows)} analysis results...")

        result_insert_sql = """
            INSERT INTO analysis_results (
                id, analysis_id, canal_detected, tooth_detected, measurement_available,
                distance_pixels, tooth_centerline_distance_pixels, morphology_json,
                detection_summary_json, clinical_summary_json, overlay_path,
                canal_mask_path, tooth_mask_path, centerline_path, distance_path,
                pdf_path, json_path, csv_path
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        result_payload = [
            (
                row["id"],
                row["analysis_id"],
                parse_bool(row["canal_detected"]),
                parse_bool(row["tooth_detected"]),
                parse_bool(row["measurement_available"]),
                row["distance_pixels"],
                row["tooth_centerline_distance_pixels"],
                row["morphology_json"],
                row["detection_summary_json"],
                row["clinical_summary_json"],
                row["overlay_path"],
                row["canal_mask_path"],
                row["tooth_mask_path"],
                row["centerline_path"],
                row["distance_path"],
                row["pdf_path"],
                row["json_path"],
                row["csv_path"],
            )
            for row in result_rows
        ]
        execute_batch(tgt_cur, result_insert_sql, result_payload)
        stats["analysis_results"] = len(result_payload)

        # ---------------------------------------------------------
        # 5. Migrate Audit Logs
        # ---------------------------------------------------------
        logger.info("Extracting audit_logs from SQLite...")
        src_cur.execute("""
            SELECT id, clinic_id, user_id, action, resource_type, resource_id, timestamp, ip_address, metadata_json
            FROM audit_logs
            ORDER BY timestamp ASC
        """)
        audit_rows = src_cur.fetchall()
        logger.info(f"Migrating {len(audit_rows)} audit logs...")

        audit_insert_sql = """
            INSERT INTO audit_logs (id, clinic_id, user_id, action, resource_type, resource_id, timestamp, ip_address, metadata_json)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        audit_payload = [
            (
                row["id"],
                row["clinic_id"],
                row["user_id"],
                row["action"],
                row["resource_type"],
                row["resource_id"],
                parse_datetime(row["timestamp"]),
                row["ip_address"],
                row["metadata_json"],
            )
            for row in audit_rows
        ]
        execute_batch(tgt_cur, audit_insert_sql, audit_payload)
        stats["audit_logs"] = len(audit_payload)

        # Simulation check for Step 22 Rollback Test
        if simulate_error:
            raise RuntimeError("SIMULATED_MIGRATION_FAILURE_FOR_ROLLBACK_TEST")

        # Commit target transaction
        tgt_conn.commit()
        stats["status"] = "COMMITTED"
        logger.info("PostgreSQL transaction successfully committed!")

    except Exception as exc:
        logger.error(f"Migration error encountered: {exc}. Rolling back target transaction...")
        tgt_conn.rollback()
        stats["status"] = "ROLLED_BACK"
        stats["error"] = str(exc)
        raise
    finally:
        src_conn.close()
        tgt_conn.close()

    return stats


def main():
    parser = argparse.ArgumentParser(description="Deterministic SQLite to PostgreSQL Migration Utility")
    parser.add_argument(
        "--source",
        type=str,
        default="instance/dental_nerve.db",
        help="Path to source SQLite database file",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=os.environ.get("DRYRUN_DATABASE_URL", os.environ.get("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/dental_nerve_migration_dryrun")),
        help="Target PostgreSQL connection URL",
    )
    parser.add_argument(
        "--simulate-error",
        action="store_true",
        help="Simulate failure to test transactional rollback",
    )
    args = parser.parse_args()

    source_path = Path(args.source)
    logger.info("============================================================")
    logger.info("PHASE 7F-2: SQLITE -> POSTGRESQL DRY-RUN MIGRATION")
    logger.info("============================================================")
    logger.info(f"Source SQLite: {source_path}")
    logger.info(f"Target Postgres: {args.target.split('@')[-1] if '@' in args.target else args.target}")

    stats = migrate_data(source_path, args.target, simulate_error=args.simulate_error)
    logger.info(f"Migration Summary: {stats}")


if __name__ == "__main__":
    main()
