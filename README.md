---
title: AI-Assisted Dental Nerve Mapping
emoji: 🦷
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# AI-Assisted Dental Nerve Mapping & Morphological Analysis Platform

> **Clinical Decision Support System for Preoperative Inferior Alveolar Nerve & Mandibular Canal Assessment**  
> *Academic Submission & Release Candidate (Phase 7F-3 Frozen Baseline)*

---

## 1. Project Purpose & Clinical Context

During mandibular oral surgical procedures—specifically third molar (wisdom tooth) odontectomy, dental implant placement, and sagittal split osteotomies—iatrogenic injury to the **Inferior Alveolar Nerve (IAN)** represents a severe clinical complication that can lead to permanent paresthesia, dysesthesia, or complete numbness of the lower lip, chin, and anterior mandibular teeth.

This platform provides an **automated, AI-assisted clinical decision support system** that segments the mandibular canal and adjacent dental anatomy from dental panoramic radiographs (OPGs). The system extracts anatomical centerlines, computes quantitative proximity metrics (tooth-to-canal distance in pixels and millimeters), identifies morphological high-risk proximity zones, and automatically compiles standardized clinical radiology reports (PDF, JSON, CSV) within an isolated, multi-tenant clinical workflow.

---

## 2. Key System Capabilities

- **AI-Powered Anatomical Segmentation**: Real-time instance segmentation of the mandibular canal (Class 5) and associated molar structures (Class 11) using fine-tuned YOLOv8s-seg architecture.
- **Morphological & Topological Processing**: Automated extraction of the continuous neural canal centerline via topological skeletonization (Lee's algorithm), computing local canal curvature, vertical trajectory, and anatomical entry/exit boundaries.
- **Quantitative Proximity Measurement**: Euclidean distance transformation calculating minimal tooth-to-canal clearance, highlighting critical proximity zones (< 2.0 mm warning thresholds).
- **Multi-Tenant Clinical Architecture**: Strict clinic-level data segregation preventing cross-tenant access and maintaining multi-tenant database foreign-key invariants.
- **Role-Based Access Control (RBAC)**: Distinct, authenticated permissions for **Clinic Owners** (practice management, doctor roster, clinic history, audit logs) and **Practicing Doctors** (radiograph upload, automated inference, personal history).
- **Clinical Artifact & Report Generation**: Automatic generation of clinical overlay visualizations, binary segmentation masks, centerline maps, distance heatmaps, and downloadable PDF/JSON/CSV clinical reports.
- **HIPAA/GDPR Security Controls**: Session security, CSRF protection, brute-force rate limiting, server-side data scoping, and automated metadata privacy scrubbing.
- **Immutable Clinical Audit Trail**: Complete temporal tracking of authentication, clinical analysis lifecycle, artifact inspection, and report downloads.

---

## 3. System Architecture & Component Hierarchy

```
AI-Assisted Dental Nerve Mapping Platform
│
├── webapp/                             # Flask Web Application & Presentation Layer
│   ├── analysis/                       # Clinical Analysis Blueprint & Routes
│   ├── auth/                           # Authentication, Passwords & RBAC Decorators
│   ├── clinic/                         # Clinic Owner Practice & Doctor Management
│   ├── health/                         # Liveness & Readiness Probes (/health/live, /health/ready)
│   ├── main/                           # Dashboard, Scoped History & Practitioner Profile
│   ├── audit/                          # Audit Logging Service & Event Definitions
│   ├── models/                         # SQLAlchemy Multi-Tenant ORM Data Models
│   ├── static/                         # CSS Design System & Client-Side JavaScript
│   └── templates/                      # Jinja2 Semantic HTML5 Templates & Medical Disclaimers
│
├── dental_nerve_mapping/               # Core AI & Image Processing Engine
│   ├── inference/                      # YOLOv8 Predictor, ROI Cropper & Mask Postprocessing
│   ├── pipeline/                       # End-to-End DentalAnalyzer Pipeline Coordinator
│   ├── morphology/                     # Skeletonization, Centerline & Curvature Extractor
│   ├── distance/                       # Euclidean Distance Transform & Proximity Engine
│   ├── visualization/                  # Multi-Layer Clinical Overlay Generator
│   ├── report/                         # PDF (ReportLab), JSON, and CSV Exporters
│   └── evaluation/                     # Metric Calculation (IoU, Dice, Precision, Recall)
│
├── models/                             # Production Model Checkpoints
│   └── best.pt                         # Locked Fine-Tuned YOLOv8s-seg Weights (SHA-256 verified)
│
├── migrations/                         # Alembic Versioned Database Migrations
│   └── versions/                       # 001_initial_baseline (PostgreSQL & SQLite Schema)
│
├── scripts/                            # Operational & Migration Utilities
│   ├── migrate_sqlite_to_postgres.py  # Zero-Data-Loss Transactional Migration Script
│   ├── validate_dryrun_migration.py   # Comprehensive Post-Migration Integrity Validator
│   ├── smoke_test_postgres.py         # PostgreSQL Engine Smoke & Write Test Suite
│   ├── test_rollback.py               # Simulated Transaction Failure & Rollback Verifier
│   └── verify_submission_demo.py      # End-to-End Demo Workflow & Security Test
│
└── tests/                              # Automated Pytest Regression Test Suite (127 Tests)
```

---

## 4. AI Pipeline & Mathematical Methodology

The automated clinical inference pipeline operates in six deterministic stages:

1. **Inference & Mask Generation**: The input radiograph is processed through the fine-tuned `YOLOv8s-seg` neural network at confidence threshold `0.25`. Raw prediction logits produce multi-class binary masks for the mandibular canal and molar teeth.
2. **Canal Mask Isolation & Morphological Filtering**: Morphological closing and contour filtering isolate the continuous mandibular canal lumen.
3. **Tooth Geometry Extraction**: The combined tooth mask isolates coronal and radicular boundaries of interest.
4. **Topological Skeletonization**: Lee's skeletonization extracts the 1-pixel-wide central path of the canal. Spline interpolation parameterizes the 2D curve $C(t) = (x(t), y(t))$.
5. **Euclidean Distance Transform**:
   $$\text{dist}(p, \text{Tooth}) = \min_{q \in \partial \text{Tooth}} \|p - q\|_2$$
   The minimum spatial clearance between the tooth apex and canal superior border is quantitatively calculated in pixels and millimeters.
6. **Multi-Layer Clinical Visualizer**: Composes a high-contrast clinical overlay blending the original radiograph, green canal boundary, yellow centerline, red apex proximity indicator, and metric callout box.

---

## 5. Clinical Roles & RBAC Matrix

| Feature / Action | Anonymous User | Practicing Doctor | Clinic Owner |
| :--- | :---: | :---: | :---: |
| View Public Login / Register | Allowed | Redirect to Dashboard | Redirect to Dashboard |
| Practice Registration | Allowed | Blocked (Session Active) | Blocked (Session Active) |
| Clinical Dashboard | Blocked (401) | Doctor Dashboard | Owner Dashboard (KPIs) |
| Upload & Analyze Radiograph | Blocked (401) | **Allowed** | Blocked (403 - Practice Role) |
| View Personal Analysis History | Blocked (401) | **Allowed (Own Cases Only)** | **Allowed (Clinic-Wide View)** |
| View Analysis Detail & Overlay | Blocked (401) | **Allowed (Own Cases Only)** | **Allowed (Clinic-Wide Cases)** |
| Download PDF/JSON/CSV Reports | Blocked (401) | **Allowed (Own Cases Only)** | **Allowed (Clinic-Wide Cases)** |
| Cross-Clinic Analysis Access | Blocked (401) | **Denied (HTTP 404)** | **Denied (HTTP 404)** |
| Doctor Account Management | Blocked (401) | Blocked (403) | **Allowed (`/clinic/doctors`)** |
| Immutable Audit Log Access | Blocked (401) | Blocked (403) | **Allowed (`/clinic/audit`)** |

---

## 6. Multi-Tenant Database Architecture

The data architecture enforces multi-tenancy through primary keys (`VARCHAR(36)` UUIDs) and foreign key relationships with strict deletion behaviors:

```
+-------------------------------------------------------------+
|                           clinics                           |
|-------------------------------------------------------------|
| id (PK, UUID) | name | email (UQ) | is_active | created_at  |
+-------------------------------------------------------------+
       |                                          |
       | 1:N (RESTRICT)                           | 1:N (RESTRICT)
       v                                          v
+------------------------------------+   +------------------------------------+
|               users                |   |              analyses              |
|------------------------------------|   |------------------------------------|
| id (PK, UUID)                      |   | id (PK, UUID)                      |
| clinic_id (FK -> clinics.id)       |   | clinic_id (FK -> clinics.id)       |
| role (CLINIC_OWNER / DOCTOR)       |   | user_id (FK -> users.id)           |
| name | email (UQ) | password_hash  |   | status | storage_dir | created_at  |
+------------------------------------+   +------------------------------------+
       |                                          |
       | 1:N (SET NULL)                           | 1:1 (CASCADE)
       v                                          v
+------------------------------------+   +------------------------------------+
|             audit_logs             |   |          analysis_results          |
|------------------------------------|   |------------------------------------|
| id (PK, UUID)                      |   | id (PK, UUID)                      |
| clinic_id (FK -> clinics.id)       |   | analysis_id (FK -> analyses.id)    |
| user_id (FK -> users.id)           |   | canal_detected | measurement_avail |
| action | timestamp | metadata_json |   | distance_pixels | overlay_path     |
+------------------------------------+   +------------------------------------+
```

- **Invariant**: For every `Analysis`, `analysis.clinic_id == analysis.user.clinic_id`.
- **Foreign Key Constraints**:
  - `users.clinic_id` $\to$ `clinics.id` (`ON DELETE RESTRICT`)
  - `analyses.clinic_id` $\to$ `clinics.id` (`ON DELETE RESTRICT`)
  - `analyses.user_id` $\to$ `users.id` (`ON DELETE RESTRICT`)
  - `analysis_results.analysis_id` $\to$ `analyses.id` (`ON DELETE CASCADE`)
  - `audit_logs.clinic_id` $\to$ `clinics.id` (`ON DELETE SET NULL`)
  - `audit_logs.user_id` $\to$ `users.id` (`ON DELETE SET NULL`)

---

## 7. Security Controls & Privacy Hardening

- **Cryptographic Security**: Passwords hashed using PBKDF2-HMAC-SHA256 with random salt (Werkzeug).
- **Session Security**: `HttpOnly` and `SameSite="Lax"` cookie protection against cross-site script inclusion and token interception.
- **CSRF Protection**: Universal Flask-WTF CSRF protection validated across all POST form submissions.
- **Brute-Force Rate Limiting**: Endpoint throttling via Flask-Limiter protecting authentication and upload routes.
- **Non-Disclosing Status Codes**: Cross-tenant attempts or unauthorized case access return **HTTP 404 Not Found** rather than 403 Forbidden to prevent clinical identifier enumeration.
- **Medical Disclaimer Protection**: Continuous clinical warning stating *"For Clinical Decision Support Only - Does Not Replace Professional Review"* rendered on all analytical and export templates.

---

## 8. Audit Logging & Compliance Tracking

All significant security and clinical actions generate structured, immutable records in the `audit_logs` table:

- `AUTH_LOGIN_SUCCESS`, `AUTH_LOGOUT`, `AUTH_LOGIN_FAILED`
- `DOCTOR_CREATED`, `DOCTOR_ACTIVATED`, `DOCTOR_DEACTIVATED`
- `ANALYSIS_CREATED`, `ANALYSIS_STARTED`, `ANALYSIS_COMPLETED`, `ANALYSIS_FAILED`
- `ANALYSIS_VIEWED`, `REPORT_DOWNLOADED`, `ARTIFACT_VIEWED`

**Automated Metadata Privacy Scrubber**:
Before storing contextual JSON metadata, recursive scrubbing redacts sensitive keys (`password`, `password_hash`, `csrf_token`, `token`, `secret`, `cookie`, `authorization`, `session`) and prevents binary image payload retention.

---

## 9. Running the Application Locally

### Prerequisites
- Python 3.10+
- Virtual Environment (`venv`)

### Installation & Execution
```powershell
# 1. Activate virtual environment
.\venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Development Server
python -m flask --app webapp run --port 5000 --debug
```
Open your browser at `http://localhost:5000`.

---

## 10. Running the Automated Test Suite

The comprehensive regression suite validates all database models, authentication workflows, RBAC matrices, tenant isolation boundaries, audit trails, and security protections:

```powershell
pytest tests/test_database.py tests/test_auth.py tests/test_clinic_owner_auth.py tests/test_doctor_management.py tests/test_history.py tests/test_tenant_history_filters.py tests/test_role_authorization.py tests/test_tenant_analysis_access.py tests/test_analysis_security.py tests/test_security_hardening.py tests/test_multitenant_models.py tests/test_multitenant_e2e.py tests/test_audit_logging.py tests/test_ui.py tests/test_production_foundation.py -v
```
**Current Baseline**: **127 / 127 Passing Tests (100% Pass Rate)**.

---

## 11. Demonstration Walkthrough (Academic Presentation)

### Step 1: Clinic Owner Login & Supervision
- Navigate to `/auth/login`.
- Sign in as Clinic Owner (`dr.smith@hospital.org` or registered owner).
- Observe Owner Dashboard: Practice Name, Doctor Count, Analysis Totals.
- Navigate to **Doctors** (`/clinic/doctors`): View practitioner roster, provision new doctor account.
- Navigate to **Audit Trail** (`/clinic/audit`): View temporal activity log.
- Sign out.

### Step 2: Doctor Login & AI Analysis Execution
- Sign in as Practicing Doctor.
- Click **+ New Analysis** (`/analysis/new`).
- Upload dental panoramic radiograph (`ANOKH-VIRDI_panoramic.jpg`).
- The system executes neural segmentation, skeletonization, and distance mapping in ~2-3 seconds.
- Inspect the **Analysis Detail** page:
  - High-resolution Clinical Overlay (Green Canal + Yellow Centerline + Red Apex Distance)
  - Quantitative metrics: Canal Detected, Tooth Detected, Proximity in pixels/mm
  - Curvature & Morphology summary
- Click **Download PDF Report**: Inspect formatted clinical radiology report.
- Click **Download JSON** / **Download CSV**: Inspect raw clinical data outputs.
- Navigate to **My History** (`/history`): Verify own analysis appears with status `COMPLETED`.
- Sign out.

### Step 3: Owner Multi-Doctor Supervision
- Sign back in as Clinic Owner.
- Navigate to **Clinic History** (`/history`):
  - Observe the newly completed analysis performed by the doctor.
  - Inspect analysis detail and clinical reports.

---

## 12. Locked AI Baseline & Evaluation Metrics

The production neural network weights are frozen and verified:
- **Checkpoint**: [`models/best.pt`](file:///c:/Nerve%20mapping/models/best.pt)
- **Model SHA-256**: `facd4123dedecd41afca69f71ed91a23557b832d9b118e898b451ebe2723bd4c`
- **Operating Confidence**: `0.25`

### Locked Evaluation Metrics (Test Set):
- **Precision**: `75.85%`
- **Recall**: `44.18%`
- **F1 Score**: `55.84%`
- **Mean IoU**: `36.75%`
- **Mean Dice**: `45.46%`

### Reference Test Inference Output:
```powershell
python analyzer_run.py
```
- `success`: `True`
- `measurement_available`: `True`
- `canal pixels`: `12011`
- `tooth pixels`: `2861`
- `centerline pixels`: `253`

---

## 13. PostgreSQL Migration Dry-Run Status (Phase 7F-2)

In Phase 7F-2, a complete dry-run migration was performed from the active SQLite database to a disposable PostgreSQL 16 database with **zero data loss**:

- **Schema Baseline**: Alembic migration `001_initial_baseline` applied 5 tables, 6 foreign keys, and 24 indexes.
- **Record Preservation**: 100% exact UUID retention, 100% password hash preservation (without rehashing), 100% JSON text content MATCH.
- **Tenant Integrity**: 0 foreign key orphans, 0 tenant invariant violations.
- **Rollback Guarantee**: Verified transactional rollback under simulated target-side error leaving zero residual records.
- **Tooling Preserved**:
  - `scripts/migrate_sqlite_to_postgres.py`
  - `scripts/validate_dryrun_migration.py`
  - `scripts/smoke_test_postgres.py`
  - `scripts/test_rollback.py`

---

## 14. Current Submission Mode vs. Future Production Infrastructure

| Dimension | Current Academic / Demo Mode (Phase 7F-3) | Future Production Target (Post-Submission) |
| :--- | :--- | :--- |
| **Database Engine** | Local SQLite (`instance/dental_nerve.db`) | Managed Cloud PostgreSQL 16 (AWS RDS / GCP Cloud SQL) |
| **Migration System** | Alembic Ready (`migrations/`) | Automated CI/CD Alembic Upgrades |
| **WSGI / App Server** | Local Flask / Werkzeug (`python -m flask`) | Gunicorn Multi-Worker (`wsgi:app`) |
| **Session & Rate Limit** | In-Memory / Signed Cookie | Shared Redis Cluster (`redis://...`) |
| **File Storage** | Local Disk (`output/analyses/<uuid>/`) | HIPAA/GDPR Encrypted Object Storage (AWS S3 SSE-KMS) |
| **Asynchronous Jobs** | Synchronous Inline Analysis | Celery / Redis Background Worker Queue |
| **Secrets Management** | Local Config / Environment Defaults | HashiCorp Vault / Cloud Secret Manager |

---

## 15. Release Candidate Verification Checklist

- [x] **AI Model Integrity**: SHA-256 Checksum Verified (`facd4123...bd4c`)
- [x] **Inference Pipeline**: 12011 canal px, 2861 tooth px, 253 centerline px
- [x] **Authentication & RBAC**: Owner & Doctor roles strictly scoped
- [x] **Tenant Data Isolation**: Cross-clinic access returns HTTP 404
- [x] **Artifact & Report Exports**: PDF, JSON, and CSV exports verified
- [x] **Audit Trail System**: 100% event tracking with zero credential leakage
- [x] **Health Check Endpoints**: `/health/live` & `/health/ready` verified
- [x] **Automated Test Suite**: 127 / 127 Passing Tests
- [x] **PostgreSQL Migration Dry-Run**: Verified with zero data loss & rollback
- [x] **Repository & Security Hygiene**: Zero hardcoded secrets, clean .gitignore

---

## 16. Academic & Medical Disclaimer

> **IMPORTANT NOTICE**: This software application is developed strictly as an academic research prototype and clinical decision support tool. It is not approved as a primary diagnostic device. All anatomical segmentations, measurements, and risk assessments must be independently verified by a licensed dental surgeon or oral radiologist prior to surgical intervention.
