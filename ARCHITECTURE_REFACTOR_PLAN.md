# Dental Nerve Mapping - Refactor Plan

## Canonical Modules

- inference/
- postprocessing/
- measurement/
- morphology/
- analysis/
- report/
- pipeline/
- utils/

## Rules

1. One responsibility per module.
2. No duplicate implementations.
3. Pipeline contains orchestration only.
4. Analysis contains business logic only.
5. Every module exposes functions.
6. No hardcoded paths.
7. No print() inside reusable modules.
8. Functions return structured data.
9. Web app only calls pipeline.
10. All outputs written by pipeline.

## Refactoring Order

- Predictor
- Mask Extractor
- Tooth Extractor
- Centerline
- Distance
- Morphology
- Risk
- Report
- Pipeline