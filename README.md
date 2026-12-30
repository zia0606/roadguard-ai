# RoadGuard AI

**RoadGuard AI** is a multi-page academic web application for historical road-accident analysis and machine-learning-based accident-severity classification. It is being developed as a TYCS Mini Project II.

> **Scope note:** the baseline model classifies the recorded severity of an accident given incident attributes. It does **not** predict whether a crash will happen, and it is not a real-time driving warning system.

## Modules

- **Overview dashboard** — dataset/model readiness and project workflow.
- **Severity prediction** — form-based inference after the model has been trained.
- **Accident hotspots** — interactive study-area coverage map for the verified Zenodo source; automatically switches to aggregated accident-coordinate clusters and record-level filters when valid latitude/longitude fields are supplied. It never invents incident locations.
- **Analytics & reports** — severity, weather, time-of-day, weekday and vehicle charts.
- **Dataset explorer** — CSV upload, schema inspection, missing values, duplicates and row preview.
- **Model evaluation** — compare a Random Forest with a most-frequent-class reference and inspect held-out metrics, a confusion matrix and per-class precision, recall and F1-score.
- **Data consistency** — standardize weekday values from the accident date because the source weekday codes use mixed conventions.
- **About RoadGuard** — project objectives, technology and limitations.

## Technology

- Frontend: HTML5, CSS3 and JavaScript
- Backend: Python Flask
- Data processing: pandas and NumPy
- Machine learning: scikit-learn Random Forest classifier
- Model persistence: joblib
- Charts: Chart.js
- Interactive maps: Leaflet with OpenStreetMap/CARTO basemaps
- Tests: pytest

## Run locally (Windows)

Install Python 3.10 or newer. Clone this repository and open the repository folder in VS Code.

```powershell
git clone https://github.com/zia0606/roadguard-ai.git
cd roadguard-ai
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py app.py
```

Open http://127.0.0.1:5000.

### Local security and configuration

RoadGuard is a local development application. It listens on `127.0.0.1` only and starts with Flask debug **off**.

| Setting | Default | Purpose |
|---|---|---|
| `ROADGUARD_DEBUG` | off | Set to `1` to opt in to Flask's debugger and reloader. Never expose it beyond your own machine. `FLASK_DEBUG` alone does not enable it. |
| `ROADGUARD_PORT` | `5000` | Port used by `py app.py`. |
| `ROADGUARD_TRUSTED_ORIGINS` | `http://127.0.0.1:<port>`, `http://localhost:<port>` | Comma-separated list that replaces the default trusted origins. |

State-changing requests (upload, train, predict) must be same-origin. A request whose `Origin` header is not a trusted local origin, or whose `Sec-Fetch-Site` header is `cross-site` or `same-site`, is rejected with HTTP 403, so another website open in your browser cannot upload data or retrain the model. Requests that send neither header (`curl`, scripts, the pytest client) are allowed, because browsers always send at least one of them. The trusted port is the port the server is actually listening on; the `Host` header is never trusted. Error responses never contain exception text, file paths or stack traces; details go to the server log.

PowerShell example for a debugging session:

```powershell
$env:ROADGUARD_DEBUG = "1"; py app.py
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

## Get the dataset

The selected open dataset is published on Zenodo:

- **Dataset:** [Accident Data of Selected Indian Highways for Accident Severity Prediction Using Machine Learning Models](https://zenodo.org/records/16946653)
- **DOI:** [10.5281/zenodo.16946653](https://doi.org/10.5281/zenodo.16946653)
- **Licence:** Creative Commons Attribution 4.0 International
- **CSV:** `ETP_4_New_Data_Accidents.csv`

From the repository root, run:

```powershell
py download_dataset.py
py inspect_dataset.py
```

`download_dataset.py` accepts a file only if its MD5 equals the published checksum (`d56fc2265d1a5819ab7638cc50613592`). A file that is too small or has a different checksum is discarded and the next source is tried; if no source verifies, the script stops with an error and leaves any existing `data/road_accidents.csv` untouched. The checksum identifies the published source file; it is not a security control. If the upstream dataset is ever revised on purpose, update the checksum constants and documentation in the same change.

The dataset is intentionally **not committed** to this repository. The source, attribution, column meanings and data-quality notes are documented in `data/README.md` and `docs/DATA_DICTIONARY.md`.

## Uploaded datasets and the active dataset

`data/road_accidents.csv` is the official source file. Uploads never write to it.

- An uploaded CSV is checked in memory first: it must be readable text CSV, within 12 MB, contain the required columns and at least one data row, have a complete and valid severity code (1–4), and use only documented codes in the code columns (day, location type, roadside, road feature, road condition, weather, vehicle). Chainage must be a non-negative number and times must be valid 24-hour `H:MM` values.
- Blank values in the other model columns are allowed and reported as warnings; they are imputed using training data only when a model is trained. `Vehicle_Type_Involved_J_V2` is optional because the source leaves it mostly empty. Nothing is repaired, dropped or rewritten, and exact repeated rows stay in the stored file.
- A valid file is saved as `data/uploads/upload_<random>.csv` and becomes the **active dataset** through the pointer file `data/active_dataset.json`. A rejected file changes nothing. Dataset summary, preview, analytics, the map, training, model status and prediction all use the active dataset.
- Whether a file is valid is separate from whether a model can be trained on it: a one-class file can be explored but cannot train.
- The checksum-gated study-area map is enabled only when the active file's content matches the published source checksum, so an unrelated upload never shows it.
- To return to the official dataset, delete `data/active_dataset.json`. If the pointer or the active upload is damaged or altered, the app falls back to the official dataset and says so on the Dataset page.

## Train and evaluate

Run from the repository root:

```powershell
py train_model.py
```

Or open **Model Evaluation** in the app and select **Train & evaluate model**.

The baseline uses a stratified 80/20 train/test split and reports accuracy, balanced accuracy, macro precision, macro recall, macro F1, per-class results and a confusion matrix. It also reports a most-frequent-class reference score and the Random Forest's accuracy difference from that reference. The training report records the dataset SHA-256 fingerprint, the model file's SHA-256, the training time, the Python / scikit-learn / pandas / NumPy versions and the weekday-consistency audit. A saved model is used only when it was trained on the active dataset: if the dataset changes, or the model file and report do not match, predictions are refused with HTTP 503 until the model is retrained. Models trained before this check was added must be retrained once. Report only the metrics generated by your own run; no accuracy value is promised in advance.

## Run tests

```powershell
py -m pytest
```

A GitHub Actions workflow runs the test suite on pushes and pull requests. The tests use synthetic data and mocked downloads, so they need neither the real dataset nor internet access.

## Repository layout

```text
roadguard-ai/
├── app.py
├── download_dataset.py
├── inspect_dataset.py
├── train_model.py
├── requirements.txt
├── services/
├── templates/
├── static/
├── data/
├── models/
├── reports/
├── docs/
└── tests/
```

## Important research limitations

1. The data contains reported accidents only. Without non-accident road/time observations and traffic-exposure measures, it cannot support crash-occurrence probability.
2. `Causes_D` is excluded because it may be established after an incident.
3. `Vehicle_Type_Involved_J_V2` is excluded because it is mostly missing in the inspected public copy.
4. Vehicle type is an attribute of a recorded accident, so this is retrospective severity classification, not a pre-event warning model.
5. The selected dataset has chainage values but no latitude/longitude or per-row highway-segment identifier. The map displays the four study areas and published record totals as geographic coverage references only; it does not plot individual accidents. A record-level hotspot map requires verified coordinates or a documented road-and-chainage calibration.
6. The inspected CSV copy contained many exact repeated rows. The app reports them and uses a deduplicated analysis view to reduce duplicate leakage, while preserving the original CSV. Because there is no unique accident ID, this remains a documented assumption.
7. The raw weekday codes are inconsistent with calendar dates in part of the source. RoadGuard derives ISO weekday values (Monday = 1 through Sunday = 7) from Date for model features and charts, and reports source-code mismatches.
8. The random stratified holdout samples the pooled dataset. The absence of a highway-segment identifier prevents a leave-one-corridor-out evaluation, so the score should not be described as proof of generalisation to unseen highways.
9. Uploaded files are checked for schema and documented codes, not for whether the records are true. The app cannot tell a real accident record from an invented one.
10. The model is an academic prototype, not a certified safety tool. Do not use it for real-time driving, enforcement or emergency-response decisions.
## Academic documents

Draft synopsis, data dictionary, research-paper structure, map methodology, test plan and viva questions are available in `docs/`. Replace placeholders with your college details and insert actual experimental results after training. Follow your department's required format if it differs.

## Dataset citation

Khanum, H., Garg, A., Faheem, D. M. I., & Kulkarni, R. (2025). *Accident Data of Selected Indian Highways for Accident Severity Prediction Using Machine Learning Models* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.16946653

## Licence

The application source code is released under the MIT License. The external accident dataset retains its own CC BY 4.0 terms and attribution requirements.
