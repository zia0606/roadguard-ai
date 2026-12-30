# RoadGuard AI test plan

## Functional tests

| ID | Test | Expected result |
|---|---|---|
| T01 | Open / | Overview renders successfully |
| T02 | Open all six other pages | Each page renders successfully |
| T03 | Check /api/health without dataset | Running status; dataset false; model false |
| T04 | Upload valid selected CSV | Validated in memory, stored under `data/uploads/` with a generated name, becomes the active dataset; `data/road_accidents.csv` is unchanged |
| T05 | Upload unrelated CSV | Rejected (422) with missing-column explanation; nothing changes on disk |
| T06 | Upload non-CSV file (wrong extension, binary, zip, malformed) | Rejected (400); nothing changes on disk |
| T07 | Upload empty or header-only file | Rejected; official and previously active dataset preserved |
| T08 | Open dataset preview | Column headers and first records shown |
| T09 | Open analytics without dataset | Clear empty-state message |
| T10 | Open hotspots without coordinates | Map readiness limitation explained |
| T11 | Train without dataset | User-friendly error |
| T12 | Train with valid dataset | Pipeline and metrics saved |
| T13 | Predict before training, or with a stale model | HTTP 503 with the reason (for example `dataset_changed`) |
| T14 | Predict after training with complete inputs | Severity class and class-score distribution returned |
| T15 | Submit a missing or invalid prediction field | HTTP 400 naming each failing field |
| T16 | Upload over 12 MB | HTTP 413; nothing changes on disk |
| T17 | Upload with severity, weather, vehicle, chainage or time values outside the codebooks | Rejected (422) listing column, count and examples |
| T18 | Upload a valid file while a model exists | Model is reported stale immediately; predictions refused until retraining |
| T19 | Damage the active-dataset pointer or the active upload | App falls back to the official dataset and shows a warning |
| T20 | Prediction JSON is an array, string, number, null, empty or malformed | HTTP 400, never 500 |
| T21 | Predict with a documented code absent from the training data (for example location type 3) | HTTP 422 explaining why |
| T22 | POST upload, train or predict with a foreign `Origin` or `Sec-Fetch-Site: cross-site` | HTTP 403; nothing runs |
| T23 | Start the app with no environment variables | Debug off, bound to 127.0.0.1 |
| T24 | Force an internal error in an API route | Generic message; no exception text or path in the response |
| T25 | Downloader receives a checksum-mismatched file, or every source fails | Error raised; existing `road_accidents.csv` untouched; no temp file left |
| T26 | Interrupt model saving | Old artifacts unchanged or detected as stale; no temp files left |

## Model evaluation protocol

1. Record the exact dataset source, filename, checksum and version.
2. Inspect and preserve the raw source file; perform transformations in the pipeline.
3. Keep the test split separate from training and model tuning.
4. Use a stratified split and fixed seed for the initial reproducible experiment.
5. Report accuracy, balanced accuracy, macro precision, macro recall, macro F1 and confusion matrix.
6. Review class-specific false negatives and false positives.
7. State that the target represents severity conditional on a reported accident.
8. Do not claim causality or generalisation beyond the selected highway sample.

## Manual browser checklist

- [ ] Sidebar navigation works on desktop and mobile.
- [ ] Dataset upload displays validation errors clearly.
- [ ] Dataset schema and preview tables are readable.
- [ ] Charts use the actual uploaded dataset.
- [ ] Model training shows progress and errors.
- [ ] Metrics and confusion matrix match the generated JSON report.
- [ ] Prediction form rejects incomplete inputs.
- [ ] A rejected upload shows the column and reason and leaves the active dataset unchanged.
- [ ] After an upload, the Model and Prediction pages say the saved model no longer matches the dataset.
- [ ] No real-looking statistics are shown when the dataset is absent.
