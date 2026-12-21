# Repository setup

The GitHub repository is available at https://github.com/zia0606/roadguard-ai.

## Clone the repository

    git clone https://github.com/zia0606/roadguard-ai.git
    cd roadguard-ai

## Local development

Create and activate a virtual environment, install the requirements and run the Flask application:

    py -m venv .venv
    .venv\Scripts\Activate.ps1
    py -m pip install -r requirements.txt
    py app.py

Never commit the local .venv, the downloaded accident CSV, generated .joblib model files or generated JSON reports. These are excluded by .gitignore.

## Dataset

Run py download_dataset.py from the repository root to fetch the attributed CSV. Inspect it before training.
