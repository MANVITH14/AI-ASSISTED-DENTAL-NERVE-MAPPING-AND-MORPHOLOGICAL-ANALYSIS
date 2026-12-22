import sys
import sqlite3
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webapp import create_app, db
from webapp.models.clinic import Clinic
from webapp.models.user import User
from webapp.models.analysis import Analysis
from webapp.models.result import AnalysisResult
from webapp.models.audit_log import AuditLog

db_path = Path("instance/dental_nerve.db")
print(f"Checking SQLite database at: {db_path.resolve()}")
print(f"Exists: {db_path.exists()}")

if db_path.exists():
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    print("Tables in SQLite database:", tables)
    if "alembic_version" in tables:
        version = cur.execute("SELECT version_num FROM alembic_version").fetchall()
        print("Alembic version in SQLite:", version)
    else:
        print("alembic_version table status: Not present (database matches initial baseline schema directly)")
    
    for t in ['clinics', 'users', 'analyses', 'analysis_results', 'audit_logs']:
        if t in tables:
            count = cur.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            print(f"  Table '{t}': {count} rows")
        else:
            print(f"  Table '{t}': MISSING")
    con.close()

# Inspect Flask App and ORM Models
app = create_app("development")
with app.app_context():
    print("\nORM Metadata Tables:", list(db.metadata.tables.keys()))
