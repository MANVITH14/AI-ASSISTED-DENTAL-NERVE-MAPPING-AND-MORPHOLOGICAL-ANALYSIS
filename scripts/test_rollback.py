"""Phase 7F-2: Step 22 - Rollback Test for Simulated Target-Side Failure."""

import os
import sys
import sqlite3
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.migrate_sqlite_to_postgres import migrate_data
import psycopg2
from psycopg2.extras import RealDictCursor

source_path = Path("instance/dental_nerve.db")
target_url = os.environ.get(
    "DRYRUN_DATABASE_URL",
    os.environ.get("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/dental_nerve_migration_dryrun")
)
pg_dsn = target_url.replace("postgresql+psycopg2://", "postgresql://")

print("============================================================")
print("STEP 22: SIMULATED TARGET-SIDE FAILURE & ROLLBACK TEST")
print("============================================================")

# 1. Check Source SQLite State before test
con = sqlite3.connect(f"file:{source_path.resolve()}?mode=ro", uri=True)
cur = con.cursor()
src_counts_before = {t: cur.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ["clinics", "users", "analyses", "analysis_results", "audit_logs"]}
con.close()
print(f"Source SQLite row counts before test: {src_counts_before}")

# 2. Clean Target PostgreSQL Database before simulated test
conn = psycopg2.connect(pg_dsn)
conn.autocommit = True
cur = conn.cursor()
cur.execute("""
    TRUNCATE TABLE audit_logs CASCADE;
    TRUNCATE TABLE analysis_results CASCADE;
    TRUNCATE TABLE analyses CASCADE;
    TRUNCATE TABLE users CASCADE;
    TRUNCATE TABLE clinics CASCADE;
""")
conn.close()
print("Disposable target tables truncated before test.")

# 3. Trigger simulated migration failure
print("\nTriggering migration with simulate_error=True...")
error_caught = False
try:
    migrate_data(source_path, target_url, simulate_error=True)
except Exception as e:
    error_caught = True
    print(f"Expected simulated error caught: {e}")

assert error_caught, "FAIL: Expected migration error was not raised!"

# 4. Verify PostgreSQL target is completely clean (transaction rolled back)
conn = psycopg2.connect(pg_dsn)
cur = conn.cursor(cursor_factory=RealDictCursor)
tgt_counts_after = {}
for t in ["clinics", "users", "analyses", "analysis_results", "audit_logs"]:
    cur.execute(f"SELECT count(*) FROM {t}")
    cnt = cur.fetchone()["count"]
    tgt_counts_after[t] = cnt
    assert cnt == 0, f"FAIL: Table '{t}' has {cnt} un-rolled-back records!"
conn.close()

print(f"Target PostgreSQL counts after rollback: {tgt_counts_after}")
print("PostgreSQL Transaction Rollback Guarantee: PASS (0 residual records)")

# 5. Verify Source SQLite is completely untouched
con = sqlite3.connect(f"file:{source_path.resolve()}?mode=ro", uri=True)
cur = con.cursor()
src_counts_after = {t: cur.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ["clinics", "users", "analyses", "analysis_results", "audit_logs"]}
con.close()
assert src_counts_before == src_counts_after, f"FAIL: SQLite modified during failed migration! {src_counts_before} vs {src_counts_after}"
print(f"Source SQLite counts after rollback: {src_counts_after}")
print("Source SQLite Immutability: PASS")

# 6. Re-populate clean dry-run data in target PostgreSQL
print("\nRe-populating target PostgreSQL with clean data...")
migrate_data(source_path, target_url, simulate_error=False)
print("Target PostgreSQL restored with clean migrated data.")

print("\n============================================================")
print("STEP 22 ROLLBACK TEST: 100% PASS")
print("============================================================")
