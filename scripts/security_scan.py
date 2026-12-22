"""Phase 7F-3: Step 15 - Automated Security & Credential Scanner."""

import re
import sys
from pathlib import Path

root_dir = Path(".").resolve()
ignore_dirs = {".git", ".venv", "venv", "__pycache__", "instance", ".pytest_cache", "scratch", "output", "data"}

print("============================================================")
print("STEP 15: CODEBASE SECURITY & CREDENTIAL SCAN")
print("============================================================")

suspicious_patterns = [
    (r"(?i)(api_key|apikey)\s*=\s*['\"][a-zA-Z0-9_\-]{16,}['\"]", "Hardcoded API Key"),
    (r"(?i)(secret_key)\s*=\s*['\"][a-zA-Z0-9_\-]{20,}['\"]", "Hardcoded Secret Key"),
    (r"(?i)(password|passwd|pwd)\s*=\s*['\"][^'\"]{6,}['\"]", "Hardcoded Password"),
    (r"(?i)DATABASE_URL\s*=\s*['\"]postgres(?:ql)?:\/\/[^:]+:[^@]+@", "Hardcoded Production DB URI"),
]

scanned_files = 0
violations = []

for py_path in root_dir.rglob("*.py"):
    if any(part in ignore_dirs for part in py_path.parts):
        continue
    # Skip test files where test fixtures define dummy passwords
    if "test" in py_path.name.lower() or "tests" in py_path.parts:
        continue

    scanned_files += 1
    content = py_path.read_text(encoding="utf-8", errors="ignore")
    for pattern, desc in suspicious_patterns:
        matches = re.finditer(pattern, content)
        for m in matches:
            matched_line = m.group(0)
            # Allow fallback dev dummy secrets with explicit warnings or env lookups
            if "dev-dental-nerve-mapping" in matched_line or "os.environ.get" in matched_line:
                continue
            violations.append((str(py_path.relative_to(root_dir)), desc, matched_line[:40]))

print(f"Scanned Python Source Files: {scanned_files}")
print(f"Detected Hardcoded Secrets / Insecure Credentials: {len(violations)}")

if violations:
    for f, desc, snippet in violations:
        print(f"  [VIOLATION] {f}: {desc} ({snippet}...)")
    sys.exit(1)
else:
    print("Security Scan Result: PASS (Zero hardcoded secrets or credentials found)")
    print("============================================================")
    sys.exit(0)
