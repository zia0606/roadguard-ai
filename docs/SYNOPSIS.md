# Project Synopsis

## Title
**RoadGuard AI: Road Accident Severity Classification and Interactive Accident Analytics Using Machine Learning**

## Introduction
Road accidents are recorded with attributes such as date, time, location category, road configuration, weather and vehicle type. Analysing such records can help students and researchers understand how accident severity is distributed across these recorded conditions. RoadGuard AI is proposed as a multi-page web application that combines historical-data analytics with a supervised machine-learning baseline.

## Problem statement
Historical accident records are often stored as tabular files. Manually inspecting such files and comparing severity patterns across attributes can be difficult. A compact application that validates the dataset, visualises recorded patterns and evaluates a severity classifier can make this analysis easier to understand and reproduce.

## Aim
To design and implement a web-based system that analyses historical road-accident records and classifies recorded accident severity using machine learning.

## Objectives
1. Select and document a licensed accident-level dataset.
2. Inspect schema, class distribution, missing values and duplicates.
3. Clean and transform relevant input features.
4. Train a Random Forest classifier for accident-severity categories.
5. Evaluate the model using a held-out test set and class-aware metrics.
6. Build a multi-page dashboard for prediction, analytics and dataset exploration.
7. Document limitations and safe interpretation of outputs.

## Proposed system
The application uses HTML, CSS and JavaScript for the interface and Python Flask for the local web server. pandas and NumPy perform data processing. scikit-learn builds a preprocessing and Random Forest classification pipeline. Chart.js displays accident summaries. The system contains overview, severity prediction, accident hotspot readiness, analytics, dataset explorer, model evaluation and project-information pages.

## Dataset
The selected dataset is *Accident Data of Selected Indian Highways for Accident Severity Prediction Using Machine Learning Models*, published on Zenodo (DOI 10.5281/zenodo.16946653). The Zenodo record reports 8,116 records across four selected highway projects. Inspection of the public CSV copy found 4,063 exact repeated row occurrences, leaving 4,053 unique rows after exact-repeat review. Because there is no unique incident ID, this is a documented analysis assumption; the original CSV remains unchanged. The actual CSV is downloaded by the student and inspected before model training.

## Methodology
Dataset sourcing → schema inspection → cleaning → feature engineering → stratified train/test split → Random Forest training → held-out evaluation → application integration → testing.

## Expected outcome
A functional local web application, documented dataset, reproducible machine-learning pipeline, actual model evaluation report, test evidence, research paper and viva presentation.

## Scope and limitations
The current target is recorded severity conditional on an accident record; it is not crash-occurrence probability. The chosen CSV does not provide latitude/longitude or a highway-segment identifier, so geographic hotspot mapping depends on obtaining additional verified location data. The project is an academic prototype and not a certified warning system.
