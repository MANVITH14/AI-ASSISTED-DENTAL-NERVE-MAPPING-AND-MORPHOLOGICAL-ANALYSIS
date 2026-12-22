"""Phase 7F-2: Migration Integrity and Verification Suite (Steps 8-15).

Verifies:
- Step 8: Password Hash Integrity
- Step 9: ID Preservation
- Step 10: Foreign Key Integrity
- Step 11: Tenant Invariant
- Step 12: Audit Log Integrity
- Step 13: Row Count Comparison
- Step 14: Record Hash / Content Validation
- Step 15: Artifact Reference Validation
"""

import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Any, Tuple

import psycopg2
from psycopg2.extras import RealDictCursor


def sha256_text(val: Any) -> str:
    """Compute SHA-256 hash of text/json value."""
    if val is None:
        return "NULL"
    return hashlib.sha256(str(val).encode("utf-8")).hexdigest()


def run_validation(source_db_path: Path, target_pg_url: str):
    print("============================================================")
    print("PHASE 7F-2: DRY-RUN MIGRATION INTEGRITY VALIDATION")
    print("============================================================")

    # 1. Connect to SQLite
    sqlite_uri = f"file:{source_db_path.resolve()}?mode=ro"
    src_conn = sqlite3.connect(sqlite_uri, uri=True)
    src_conn.row_factory = sqlite3.Row
    src_cur = src_conn.cursor()

    # 2. Connect to PostgreSQL
    pg_dsn = target_pg_url.replace("postgresql+psycopg2://", "postgresql://")
    tgt_conn = psycopg2.connect(pg_dsn)
    tgt_cur = tgt_conn.cursor(cursor_factory=RealDictCursor)

    all_passed = True

    # ---------------------------------------------------------
    # STEP 13: ROW COUNT COMPARISON
    # ---------------------------------------------------------
    print("\n--- STEP 13: ROW COUNT COMPARISON ---")
    tables = ["clinics", "users", "analyses", "analysis_results", "audit_logs"]
    row_counts_sqlite = {}
    row_counts_postgres = {}
    
    print(f"{'TABLE':<20} {'SQLITE':<10} {'POSTGRES':<10} {'RESULT':<10}")
    print("-" * 52)
    for t in tables:
        src_cur.execute(f"SELECT count(*) FROM {t}")
        s_cnt = src_cur.fetchone()[0]
        tgt_cur.execute(f"SELECT count(*) FROM {t}")
        p_cnt = tgt_cur.fetchone()["count"]
        row_counts_sqlite[t] = s_cnt
        row_counts_postgres[t] = p_cnt
        result = "MATCH" if s_cnt == p_cnt else "MISMATCH"
        if result != "MATCH":
            all_passed = False
        print(f"{t:<20} {s_cnt:<10} {p_cnt:<10} {result:<10}")

    # ---------------------------------------------------------
    # STEP 8: PASSWORD HASH INTEGRITY
    # ---------------------------------------------------------
    print("\n--- STEP 8: PASSWORD HASH INTEGRITY ---")
    src_cur.execute("SELECT id, email, password_hash FROM users ORDER BY id")
    s_users = {r["id"]: r for r in src_cur.fetchall()}
    tgt_cur.execute("SELECT id, email, password_hash FROM users ORDER BY id")
    p_users = {r["id"]: r for r in tgt_cur.fetchall()}

    pwd_matches = 0
    pwd_mismatches = 0
    for uid, s_user in s_users.items():
        p_user = p_users.get(uid)
        if p_user and s_user["password_hash"] == p_user["password_hash"]:
            pwd_matches += 1
        else:
            pwd_mismatches += 1
            all_passed = False

    print(f"Users Evaluated: {len(s_users)}")
    print(f"Password Hash Matches: {pwd_matches}")
    print(f"Password Hash Mismatches: {pwd_mismatches}")
    print(f"Password Hash Integrity Result: {'PASS' if pwd_mismatches == 0 else 'FAIL'}")

    # ---------------------------------------------------------
    # STEP 9: ID PRESERVATION
    # ---------------------------------------------------------
    print("\n--- STEP 9: ID PRESERVATION ---")
    for t in tables:
        src_cur.execute(f"SELECT id FROM {t} ORDER BY id")
        s_ids = set(r["id"] for r in src_cur.fetchall())
        tgt_cur.execute(f"SELECT id FROM {t} ORDER BY id")
        p_ids = set(r["id"] for r in tgt_cur.fetchall())
        
        diff = s_ids.symmetric_difference(p_ids)
        res = "PASS" if len(diff) == 0 else "FAIL"
        if res != "PASS":
            all_passed = False
        print(f"{t} IDs preserved: {res} (SQLite: {len(s_ids)}, Postgres: {len(p_ids)})")

    # ---------------------------------------------------------
    # STEP 10: FOREIGN KEY INTEGRITY
    # ---------------------------------------------------------
    print("\n--- STEP 10: FOREIGN KEY INTEGRITY ---")
    orphan_checks = [
        ("users.clinic_id -> clinics.id", "SELECT u.id FROM users u LEFT JOIN clinics c ON u.clinic_id = c.id WHERE c.id IS NULL"),
        ("analyses.clinic_id -> clinics.id", "SELECT a.id FROM analyses a LEFT JOIN clinics c ON a.clinic_id = c.id WHERE c.id IS NULL"),
        ("analyses.user_id -> users.id", "SELECT a.id FROM analyses a LEFT JOIN users u ON a.user_id = u.id WHERE u.id IS NULL"),
        ("analysis_results.analysis_id -> analyses.id", "SELECT r.id FROM analysis_results r LEFT JOIN analyses a ON r.analysis_id = a.id WHERE a.id IS NULL"),
        ("audit_logs.clinic_id -> clinics.id", "SELECT l.id FROM audit_logs l LEFT JOIN clinics c ON l.clinic_id = c.id WHERE l.clinic_id IS NOT NULL AND c.id IS NULL"),
        ("audit_logs.user_id -> users.id", "SELECT l.id FROM audit_logs l LEFT JOIN users u ON l.user_id = u.id WHERE l.user_id IS NOT NULL AND u.id IS NULL"),
    ]
    
    fk_failures = 0
    for name, query in orphan_checks:
        tgt_cur.execute(query)
        orphans = tgt_cur.fetchall()
        status = "PASS (0 orphans)" if len(orphans) == 0 else f"FAIL ({len(orphans)} orphans)"
        if len(orphans) > 0:
            fk_failures += 1
            all_passed = False
        print(f"  {name}: {status}")

    # ---------------------------------------------------------
    # STEP 11: TENANT INVARIANT
    # ---------------------------------------------------------
    print("\n--- STEP 11: TENANT INVARIANT ---")
    tgt_cur.execute("""
        SELECT a.id as analysis_id, a.clinic_id as analysis_clinic, u.clinic_id as user_clinic
        FROM analyses a
        JOIN users u ON a.user_id = u.id
        WHERE a.clinic_id != u.clinic_id
    """)
    violations = tgt_cur.fetchall()
    print(f"Tenant Invariant (analysis.clinic_id == user.clinic_id): violations = {len(violations)}")
    if len(violations) > 0:
        all_passed = False
        for v in violations:
            print(f"  VIOLATION: Analysis {v['analysis_id']} clinic {v['analysis_clinic']} != User clinic {v['user_clinic']}")
    else:
        print("Tenant Invariant Result: PASS")

    # ---------------------------------------------------------
    # STEP 12: AUDIT LOG INTEGRITY
    # ---------------------------------------------------------
    print("\n--- STEP 12: AUDIT LOG INTEGRITY ---")
    src_cur.execute("SELECT id, clinic_id, user_id, action, resource_type, resource_id, metadata_json FROM audit_logs ORDER BY id")
    s_audits = {r["id"]: r for r in src_cur.fetchall()}
    tgt_cur.execute("SELECT id, clinic_id, user_id, action, resource_type, resource_id, metadata_json FROM audit_logs ORDER BY id")
    p_audits = {r["id"]: r for r in tgt_cur.fetchall()}

    audit_mismatches = 0
    for aid, s_audit in s_audits.items():
        p_audit = p_audits.get(aid)
        if not p_audit:
            audit_mismatches += 1
            continue
        for field in ["clinic_id", "user_id", "action", "resource_type", "resource_id", "metadata_json"]:
            if str(s_audit[field]) != str(p_audit[field]):
                audit_mismatches += 1
                all_passed = False

    print(f"Audit Records: SQLite={len(s_audits)}, Postgres={len(p_audits)}")
    print(f"Audit Log Integrity Result: {'PASS' if audit_mismatches == 0 else 'FAIL'}")

    # ---------------------------------------------------------
    # STEP 14: RECORD HASH / CONTENT VALIDATION
    # ---------------------------------------------------------
    print("\n--- STEP 14: RECORD HASH / CONTENT VALIDATION ---")
    src_cur.execute("""
        SELECT a.id, a.original_filename, a.stored_filename, a.storage_dir, a.status,
               r.morphology_json, r.detection_summary_json, r.clinical_summary_json,
               r.overlay_path, r.canal_mask_path, r.tooth_mask_path, r.centerline_path,
               r.distance_path, r.pdf_path, r.json_path, r.csv_path
        FROM analyses a
        LEFT JOIN analysis_results r ON a.id = r.analysis_id
        ORDER BY a.id
    """)
    s_records = {r["id"]: r for r in src_cur.fetchall()}

    tgt_cur.execute("""
        SELECT a.id, a.original_filename, a.stored_filename, a.storage_dir, a.status,
               r.morphology_json, r.detection_summary_json, r.clinical_summary_json,
               r.overlay_path, r.canal_mask_path, r.tooth_mask_path, r.centerline_path,
               r.distance_path, r.pdf_path, r.json_path, r.csv_path
        FROM analyses a
        LEFT JOIN analysis_results r ON a.id = r.analysis_id
        ORDER BY a.id
    """)
    p_records = {r["id"]: r for r in tgt_cur.fetchall()}

    content_fields = [
        "original_filename", "stored_filename", "storage_dir", "status",
        "morphology_json", "detection_summary_json", "clinical_summary_json",
        "overlay_path", "canal_mask_path", "tooth_mask_path", "centerline_path",
        "distance_path", "pdf_path", "json_path", "csv_path"
    ]

    print(f"{'FIELD':<30} {'SQLITE HASH':<16} {'POSTGRES HASH':<16} {'RESULT':<10}")
    print("-" * 74)
    for field in content_fields:
        s_hashes = [sha256_text(s_records[rec_id][field]) for rec_id in sorted(s_records.keys())]
        p_hashes = [sha256_text(p_records[rec_id][field]) for rec_id in sorted(p_records.keys())]
        
        combined_s = sha256_text("".join(s_hashes))
        combined_p = sha256_text("".join(p_hashes))
        res = "MATCH" if combined_s == combined_p else "MISMATCH"
        if res != "MATCH":
            all_passed = False
        print(f"{field:<30} {combined_s[:14]}.. {combined_p[:14]}.. {res:<10}")

    # ---------------------------------------------------------
    # STEP 15: ARTIFACT REFERENCE VALIDATION
    # ---------------------------------------------------------
    print("\n--- STEP 15: ARTIFACT REFERENCE VALIDATION ---")
    base_dir = Path(".").resolve()
    tgt_cur.execute("""
        SELECT a.id, a.stored_filename, a.storage_dir,
               r.overlay_path, r.canal_mask_path, r.tooth_mask_path,
               r.centerline_path, r.distance_path, r.pdf_path,
               r.json_path, r.csv_path
        FROM analyses a
        LEFT JOIN analysis_results r ON a.id = r.analysis_id
    """)
    p_rows = tgt_cur.fetchall()
    
    missing_art = []
    valid_art = []
    for row in p_rows:
        aid = row["id"]
        # Original image
        orig_p = base_dir / row["storage_dir"] / row["stored_filename"]
        if orig_p.exists():
            valid_art.append(str(orig_p))
        else:
            missing_art.append((aid, "original_image", str(orig_p)))

        for k in ["overlay_path", "canal_mask_path", "tooth_mask_path", "centerline_path", "distance_path", "pdf_path", "json_path", "csv_path"]:
            if row[k]:
                p = base_dir / row[k]
                if p.exists():
                    valid_art.append(str(p))
                else:
                    missing_art.append((aid, k, str(p)))

    print(f"PostgreSQL Artifact References Verified: {len(valid_art)}")
    print(f"Missing Files: {len(missing_art)}")
    if len(missing_art) > 0:
        all_passed = False
        for aid, k, path in missing_art:
            print(f"  [MISSING] Analysis {aid} {k}: {path}")
    else:
        print("Artifact Path Validation Result: PASS (Zero rewritten/broken paths)")

    src_conn.close()
    tgt_conn.close()

    print("\n============================================================")
    print(f"OVERALL INTEGRITY VALIDATION: {'PASS' if all_passed else 'FAIL'}")
    print("============================================================")
    return all_passed


if __name__ == "__main__":
    source_path = Path("instance/dental_nerve.db")
    target_url = os.environ.get(
        "DRYRUN_DATABASE_URL",
        os.environ.get("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/dental_nerve_migration_dryrun")
    )
    passed = run_validation(source_path, target_url)
    sys.exit(0 if passed else 1)
