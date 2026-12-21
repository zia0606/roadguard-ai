# RoadGuard AI: Road Accident Severity Classification and Interactive Accident Analytics Using Machine Learning

**Author:** [Student Name]  
**Department:** [Department Name], [College Name]  
**Academic Year:** [Academic Year]

## Abstract
RoadGuard AI is a web-based academic prototype for analysing historical road-accident records and classifying the severity category recorded for an accident. The system combines a multi-page interface, dataset inspection, interactive analytics and a supervised Random Forest baseline. The selected Indian highway dataset contains attributes related to weekday, time, location category, chainage, roadside, road feature, road condition, weather, vehicle type and recorded severity. Data are inspected and preprocessed before a stratified training/testing split. The model is evaluated using accuracy, balanced accuracy, macro precision, macro recall, macro F1 and a confusion matrix. The system presents historical summaries and model outputs to support learning and human interpretation. The task is severity classification conditional on an accident record; it does not estimate whether a crash will occur. Dataset limitations, feature availability, location quality and safe interpretation are discussed.

**Keywords:** Road accident analysis, accident severity, Random Forest, machine learning, data visualisation, Indian highways.

## 1. Introduction
Road-accident records provide structured information about reported incidents, including when and where an accident occurred and the recorded severity. Analysing these records can help identify patterns and support research into road safety. A web-based tool can make the data easier to inspect and communicate. Machine-learning classifiers can be evaluated as a way to model associations between recorded incident attributes and the severity category.

## 2. Problem Statement
Accident data is often distributed in CSV files that require manual inspection and separate analysis tools. This project develops an integrated application to inspect the source data, present historical patterns and evaluate a severity-classification model.

## 3. Objectives
- Verify the source and structure of a documented Indian highway accident dataset.
- Perform data-quality inspection and feature preparation.
- Train a Random Forest classifier for recorded severity categories.
- Report held-out model performance using class-aware metrics.
- Develop a multi-page dashboard for data exploration and model interaction.

## 4. Dataset Description
The selected source is Khanum et al., Accident Data of Selected Indian Highways for Accident Severity Prediction Using Machine Learning Models, Zenodo, DOI 10.5281/zenodo.16946653. Its record describes 8,116 accident observations from four highway projects. The CSV contains 13 columns. The target Accident_Severity_C has four codes: 1 fatal, 2 grievous injury, 3 minor injury and 4 no injury. A quality review of the public CSV copy identified 8,116 raw rows, including 4,063 exact repeated row occurrences; a deduplicated analysis view therefore contains 4,053 unique rows. Because no unique event identifier is supplied, exact-repeat removal is treated as a documented analysis assumption and not definitive proof of erroneous duplicate reporting. The data dictionary reports the raw and post-dedup class counts.

## 5. Methodology
The CSV is inspected for required fields, missing values and exact repeated records. The original source file is preserved; exact repeated rows are collapsed in the analysis view and before the train/test split to reduce identical-record leakage. Because the source provides no unique incident ID, this is a transparent data-quality assumption. Time is transformed into hour and minute. Categorical input fields are encoded using one-hot encoding; numeric fields are median-imputed. A Random Forest classifier is fitted on a stratified 80% training split and evaluated on the remaining 20%. A fixed random seed is used for reproducibility. The cause field is excluded because it may contain post-incident information. The second-vehicle field is excluded because it is mostly missing in the checked copy.

## 6. System Architecture
The browser interface is built with HTML, CSS and JavaScript. Flask serves the pages and exposes JSON endpoints for dataset summary, preview, analytics, model training and inference. pandas loads and summarises CSV records. scikit-learn performs preprocessing and classification. joblib saves the fitted pipeline. Chart.js renders analytical charts.

## 7. Implementation
Describe each page after capturing actual screenshots: Overview, Severity Prediction, Accident Hotspots, Analytics & Reports, Dataset Explorer, Model Evaluation and About RoadGuard. Include the exact software versions used during testing.

## 8. Experimental Setup
**Complete after running the model.** Record dataset file checksum, raw and unique row counts, exact repeats excluded, missing values, class distribution, input features, Python and library versions, train/test split, random seed and model parameters.

## 9. Results and Discussion
**Do not fill this section with assumed values.** Insert the actual accuracy, balanced accuracy, macro precision, macro recall, macro F1 and confusion matrix from reports/model_metrics.json. Discuss class-wise errors and whether the model performs consistently across all four classes. Include a baseline comparison if one is implemented.

## 10. Limitations
The dataset contains reported accidents and no matched non-accident time/road observations or traffic-exposure denominators. The model therefore classifies severity conditional on an accident record and cannot estimate crash occurrence. Vehicle type is a recorded-incident attribute, not necessarily known before an accident. The second-vehicle field is mostly missing. The dataset has chainage values but no latitude/longitude or highway-segment identifier, so a geographic hotspot map is not supported by this CSV. Dataset coverage is limited to the selected highway projects.

## 11. Ethical and Safety Considerations
The application is an educational research prototype. Its results should not be used for real-time driving, enforcement, insurance or emergency-response decisions. The model should not be presented as a causal explanation. Any deployment would require external validation, domain review, robust monitoring and governance.

## 12. Conclusion
RoadGuard AI integrates historical accident-data exploration with a reproducible severity-classification baseline. The project demonstrates data preprocessing, supervised learning, evaluation and interactive visualisation in one application. Its results must be interpreted within the dataset scope and the distinction between severity classification and crash-occurrence prediction.

## 13. Future Scope
Future work may add verified geospatial data, highway-segment identifiers, exposure-based crash-occurrence data, temporal validation, stronger model comparisons, calibrated probability analysis and additional external validation.

## References
1. Khanum, H., Garg, A., Faheem, M. I., and Kulkarni, R., Accident Data of Selected Indian Highways for Accident Severity Prediction Using Machine Learning Models, Zenodo, 2025. DOI: https://doi.org/10.5281/zenodo.16946653
2. A methodological framework for road accident severity prediction for Indian highways using machine learning models, PubMed Central. https://pmc.ncbi.nlm.nih.gov/articles/PMC12686657/
3. National Highways Authority of India, Template for Collection and Analysis of Road Accident Data to Identify the Blackspots/Accident Prone Locations. https://nhai.gov.in/nhai/sites/default/files/2020/Final%20Online%20Empanelment%20RFP-safety%20consultant%2020.10.2020-merged.pdf
