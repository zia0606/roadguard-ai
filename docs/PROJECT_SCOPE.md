# Project scope and research note

**Working title:** RoadGuard AI: Road Accident Severity Classification and Interactive Accident Analytics.

## Problem statement
Road safety agencies and researchers need accessible ways to explore historical accident records and identify patterns in recorded severity. Reviewing tabular incident records manually can make it difficult to compare severity across time, weather and road categories. RoadGuard AI provides an interactive browser-based interface and a reproducible machine-learning baseline for educational analysis.

## Prediction target
The initial supervised model predicts the recorded accident-severity category from attributes in an accident record. This is **not** the same as predicting whether an accident will occur. A crash-occurrence model needs time/road segments with no accident as well as traffic-exposure information (for example, traffic volume and vehicle-kilometres travelled).

## Objectives
1. Inspect and document the source dataset.
2. Clean and transform relevant accident-record fields.
3. Explore the distribution of recorded accidents by severity, weather, weekday, time and vehicle category.
4. Train a Random Forest classifier for the four recorded-severity classes.
5. Evaluate performance on a stratified held-out test set using accuracy, balanced accuracy, macro precision, macro recall, macro F1 and a confusion matrix.
6. Present historical summaries in a multi-page dashboard.
7. Document data limitations and safe interpretation.

## Scope
The project uses a documented, incident-level Indian-highway dataset. The application includes overview, severity prediction, location-readiness, analytics, dataset inspection, model evaluation and project-information pages. The initial location page checks whether the source contains appropriate coordinates or route identifiers; it must not manufacture geographic locations from chainage values.

## Methodology
Source verification → CSV download → schema and quality inspection → feature review → train/test split → preprocessing pipeline → Random Forest training → held-out evaluation → local web integration → testing and documentation.

## Feature selection
The baseline feature set includes day of week, time of day, urban/rural classification, chainage, roadside, road feature, road condition/geometry, weather and primary vehicle category. The reported cause field is excluded to reduce post-event information leakage. The second-vehicle field is excluded because it is missing in most rows. The baseline is a retrospective severity classification exercise, not a live risk warning.

## Safety note
This academic prototype is not a certified warning or emergency-response system. Do not rely on it for real-time driving decisions or operational road-safety decisions.
