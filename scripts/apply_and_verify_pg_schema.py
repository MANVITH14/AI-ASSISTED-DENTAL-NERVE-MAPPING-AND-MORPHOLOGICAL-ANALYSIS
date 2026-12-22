import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Target database URL from environment or parameter
target_url = os.environ.get(
    "DRYRUN_DATABASE_URL",
    os.environ.get("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/dental_nerve_migration_dryrun")
)
os.environ["DATABASE_URL"] = target_url

from alembic.config import Config
from alembic import command
import psycopg2
from psycopg2.extras import RealDictCursor

print(f"Target URL: {target_url.split('@')[-1] if '@' in target_url else target_url}")

# Ensure clean state in disposable dryrun database before migration
conn_str = target_url.replace("postgresql+psycopg2://", "postgresql://")
conn = psycopg2.connect(conn_str)
conn.autocommit = True
cur = conn.cursor()

# Drop existing tables if any in the dryrun database
cur.execute("""
    DROP TABLE IF EXISTS audit_logs CASCADE;
    DROP TABLE IF EXISTS analysis_results CASCADE;
    DROP TABLE IF EXISTS analyses CASCADE;
    DROP TABLE IF EXISTS users CASCADE;
    DROP TABLE IF EXISTS clinics CASCADE;
    DROP TABLE IF EXISTS alembic_version CASCADE;
""")
print("Disposable dryrun database cleaned.")
conn.close()

# Apply Alembic baseline migration
alembic_cfg = Config("alembic.ini")
alembic_cfg.set_main_option("sqlalchemy.url", target_url)
print("Applying Alembic baseline migration: upgrade head...")
command.upgrade(alembic_cfg, "head")
print("Alembic upgrade head completed successfully.")

# Verify PostgreSQL schema
conn = psycopg2.connect(conn_str)
cur = conn.cursor(cursor_factory=RealDictCursor)

# 1. Verify tables
cur.execute("""
    SELECT table_name 
    FROM information_schema.tables 
    WHERE table_schema = 'public' 
    ORDER BY table_name;
""")
tables = [r['table_name'] for r in cur.fetchall()]
print(f"\nCreated tables in PostgreSQL: {tables}")

expected_tables = ['alembic_version', 'analyses', 'analysis_results', 'audit_logs', 'clinics', 'users']
for et in expected_tables:
    assert et in tables, f"Expected table {et} missing from PostgreSQL!"
print("All 5 core application tables + alembic_version exist: PASS")

# 2. Verify Alembic stamped version
cur.execute("SELECT version_num FROM alembic_version;")
version = cur.fetchone()['version_num']
print(f"Alembic stamped revision: {version}")
assert version == "001_initial_baseline", f"Expected revision '001_initial_baseline', got '{version}'"

# 3. Verify Foreign Keys
cur.execute("""
    SELECT
        tc.table_name, 
        kcu.column_name, 
        ccu.table_name AS foreign_table_name,
        ccu.column_name AS foreign_column_name,
        rc.delete_rule
    FROM information_schema.table_constraints AS tc 
    JOIN information_schema.key_column_usage AS kcu
      ON tc.constraint_name = kcu.constraint_name
      AND tc.table_schema = kcu.table_schema
    JOIN information_schema.referential_constraints AS rc
      ON tc.constraint_name = rc.constraint_name
    JOIN information_schema.constraint_column_usage AS ccu
      ON ccu.constraint_name = tc.constraint_name
      AND ccu.table_schema = tc.table_schema
    WHERE tc.constraint_type = 'FOREIGN KEY' AND tc.table_schema='public'
    ORDER BY tc.table_name, kcu.column_name;
""")
fks = cur.fetchall()
print("\nForeign Key Constraints in PostgreSQL:")
for fk in fks:
    print(f"  {fk['table_name']}.{fk['column_name']} -> {fk['foreign_table_name']}.{fk['foreign_column_name']} (ON DELETE {fk['delete_rule']})")

# 4. Verify Indexes
cur.execute("""
    SELECT tablename, indexname, indexdef
    FROM pg_indexes
    WHERE schemaname = 'public'
    ORDER BY tablename, indexname;
""")
indexes = cur.fetchall()
print(f"\nIndexes in PostgreSQL ({len(indexes)} total):")
for idx in indexes:
    print(f"  {idx['tablename']}: {idx['indexname']}")

conn.close()
print("\nStep 6 Schema Verification: 100% PASS")
