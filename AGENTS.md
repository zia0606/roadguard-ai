# RoadGuard AI contributor instructions

## Project structure
- app.py: Flask routes and API endpoints.
- services/data_service.py: CSV loading, validation and descriptive summaries.
- services/model_service.py: feature construction, training, evaluation and inference.
- templates/: Jinja pages for the seven application modules.
- static/: browser-side JavaScript and CSS.
- data/: local source CSV (not committed).
- models/ and reports/: generated artifacts (not committed).

## Important research constraints
- Do not describe the baseline as crash-occurrence prediction. It classifies severity conditional on a reported accident.
- Never invent record counts, metrics, map coordinates or data fields.
- Keep Causes_D and the mostly-missing V2 vehicle field excluded unless a documented methodology justifies a change.
- Do not infer latitude/longitude or highway identity from chainage alone.
- Explain all code mappings using the cited source documentation.
- Keep human interpretation central; do not present the prototype as a certified safety tool.

## Local quality checks
    py -m pytest
    py inspect_dataset.py
    py train_model.py

When changing model features, update docs/DATA_DICTIONARY.md, docs/PROJECT_SCOPE.md, the prediction form and the test suite together.
