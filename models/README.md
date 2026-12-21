# Model artifacts

After dataset validation, model training saves:

- roadguard_severity_pipeline.joblib — fitted preprocessing and Random Forest pipeline
- ../reports/model_metrics.json — held-out evaluation metrics

Generated model files are ignored by Git because they can be reproduced from the documented dataset and training script.
