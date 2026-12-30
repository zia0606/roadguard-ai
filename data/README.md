# Dataset folder

Place the downloaded file here as road_accidents.csv.

The project uses the open Indian highway accident dataset published on Zenodo:

- Dataset: Accident Data of Selected Indian Highways for Accident Severity Prediction Using Machine Learning Models
- DOI: https://doi.org/10.5281/zenodo.16946653
- Publisher date: 26 August 2025
- Licence shown on Zenodo: Creative Commons Attribution 4.0 International
- File: ETP_4_New_Data_Accidents.csv

Download automatically from the project root with:

    py download_dataset.py

Or download the CSV manually from Zenodo and rename it to road_accidents.csv.

The CSV itself is not committed to this Git repository. This keeps the repository lightweight and ensures the original dataset attribution remains visible.

Other files in this folder are created by the app and are also not committed:

- `uploads/` holds datasets uploaded through the Dataset explorer, each under a generated name. Uploads never overwrite `road_accidents.csv`.
- `active_dataset.json` records which upload is active. Delete it to go back to the official dataset.
