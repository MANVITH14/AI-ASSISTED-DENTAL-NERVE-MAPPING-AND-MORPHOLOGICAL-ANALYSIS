# DEMO HARDENING TASK LIST (approved scope)

Core AI/CV pipeline is LOCKED. Do NOT modify models, YOLO, class IDs, masks,
centerline, distance, morphology, or working inference logic.

## Changes
- [x] CHANGE 1 - Clinical terminology (UI + reports)
- [x] CHANGE 2 - Millimetre disclaimer (UI, PDF, JSON, CSV)
- [x] CHANGE 3 - Flask error handling (app.py)
- [x] CHANGE 4 - Result page safety (result.html)
- [x] CHANGE 5 - webapp/__init__.py

## Files to modify
- [x] webapp/templates/result.html (terminology + disclaimer + image guards)
- [x] dental_nerve_mapping/report/report_builder.py (labels + scale metadata)
- [x] dental_nerve_mapping/report/pdf_report.py (disclaimer section)
- [x] webapp/app.py (validation + error handling)
- [x] webapp/templates/error.html (new)
- [x] webapp/__init__.py (new)

## Validation after changes
- [ ] Normal demo image -> success=True, canal=12011, tooth=2867, centerline=252, 51.97px, 64.35px, count=15
- [ ] Flask GET / = 200
- [ ] Report consistency UI/JSON/CSV/PDF (51.97/64.35 + disclaimer)
- [ ] Failure tests (unsupported, corrupted, no canal, no tooth, no measurement)

