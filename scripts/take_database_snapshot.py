"""Step 3: Comprehensive Read-Only Database Snapshot."""
import sqlite3
import json
from pathlib import Path

db_path = Path("instance/dental_nerve.db")
con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
con.row_factory = sqlite3.Row
cur = con.cursor()

print("============================================================")
print("SQLITE DATABASE SNAPSHOT (READ-ONLY)")
print("============================================================")

tables = ['clinics', 'users', 'analyses', 'analysis_results', 'audit_logs']
counts = {}

for table in tables:
    cur.execute(f"SELECT count(*) FROM {table}")
    cnt = cur.fetchone()[0]
    counts[table] = cnt
    print(f"Table: {table} | Row Count: {cnt}")

print("\n--- CLINICS ---")
cur.execute("SELECT id, name, email, phone, address, license_number, is_active, created_at, updated_at FROM clinics")
for row in cur.fetchall():
    print(f"  ID: {row['id']}")
    print(f"    Name: {row['name']}")
    print(f"    Email: {row['email']}")
    print(f"    Is Active: {bool(row['is_active'])}")
    print(f"    Created At: {row['created_at']}")
    print(f"    Updated At: {row['updated_at']}")

print("\n--- USERS ---")
cur.execute("SELECT id, clinic_id, role, name, email, password_hash, specialty, license_number, created_at, last_login_at, is_active FROM users")
for row in cur.fetchall():
    print(f"  ID: {row['id']}")
    print(f"    Clinic ID: {row['clinic_id']}")
    print(f"    Role: {row['role']}")
    print(f"    Name: {row['name']}")
    print(f"    Email: {row['email']}")
    print(f"    Password Hash: [REDACTED - length {len(row['password_hash']) if row['password_hash'] else 0}]")
    print(f"    Specialty: {row['specialty']}")
    print(f"    Is Active: {bool(row['is_active'])}")
    print(f"    Created At: {row['created_at']}")
    print(f"    Last Login At: {row['last_login_at']}")

print("\n--- ANALYSES ---")
cur.execute("SELECT id, clinic_id, user_id, original_filename, stored_filename, storage_dir, status, created_at, completed_at, error_message FROM analyses")
for row in cur.fetchall():
    print(f"  ID: {row['id']}")
    print(f"    Clinic ID: {row['clinic_id']}")
    print(f"    User ID: {row['user_id']}")
    print(f"    Original Filename: {row['original_filename']}")
    print(f"    Stored Filename: {row['stored_filename']}")
    print(f"    Storage Dir: {row['storage_dir']}")
    print(f"    Status: {row['status']}")
    print(f"    Created At: {row['created_at']}")
    print(f"    Completed At: {row['completed_at']}")
    print(f"    Error Message: {row['error_message']}")

print("\n--- ANALYSIS RESULTS ---")
cur.execute("SELECT id, analysis_id, canal_detected, tooth_detected, measurement_available, distance_pixels, tooth_centerline_distance_pixels, overlay_path, canal_mask_path, tooth_mask_path, centerline_path, distance_path, pdf_path, json_path, csv_path FROM analysis_results")
for row in cur.fetchall():
    print(f"  ID: {row['id']}")
    print(f"    Analysis ID: {row['analysis_id']}")
    print(f"    Canal Detected: {bool(row['canal_detected'])}")
    print(f"    Tooth Detected: {bool(row['tooth_detected'])}")
    print(f"    Measurement Available: {bool(row['measurement_available'])}")
    print(f"    Distance Pixels: {row['distance_pixels']}")
    print(f"    Tooth-Centerline Distance: {row['tooth_centerline_distance_pixels']}")
    print(f"    Overlay Path: {row['overlay_path']}")
    print(f"    Canal Mask Path: {row['canal_mask_path']}")
    print(f"    Tooth Mask Path: {row['tooth_mask_path']}")
    print(f"    Centerline Path: {row['centerline_path']}")
    print(f"    Distance Path: {row['distance_path']}")
    print(f"    PDF Path: {row['pdf_path']}")
    print(f"    JSON Path: {row['json_path']}")
    print(f"    CSV Path: {row['csv_path']}")

print("\n--- AUDIT LOGS ---")
cur.execute("SELECT id, clinic_id, user_id, action, resource_type, resource_id, timestamp, ip_address, metadata_json FROM audit_logs")
audit_rows = cur.fetchall()
print(f"  Total Audit Logs: {len(audit_rows)}")
for row in audit_rows:
    print(f"  ID: {row['id']}")
    print(f"    Clinic ID: {row['clinic_id']}")
    print(f"    User ID: {row['user_id']}")
    print(f"    Action: {row['action']}")
    print(f"    Resource: {row['resource_type']} / {row['resource_id']}")
    print(f"    Timestamp: {row['timestamp']}")

con.close()
