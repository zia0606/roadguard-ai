"""Train and evaluate the RoadGuard AI severity-classification baseline."""
from pathlib import Path
from services.model_service import train_model

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    metrics = train_model(
        ROOT / "data" / "road_accidents.csv",
        ROOT / "models" / "roadguard_severity_pipeline.joblib",
        ROOT / "reports" / "model_metrics.json",
    )
    print("Training completed.")
    print(f"Raw CSV rows:      {metrics['raw_rows']:,}")
    print(f"Exact repeats removed: {metrics['duplicate_rows_removed']:,}")
    print(f"Unique rows used:  {metrics['rows_used']:,}")
    print(f"Accuracy:          {metrics['accuracy']:.3f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.3f}")
    print(f"Macro F1:          {metrics['macro_f1']:.3f}")
    print(f"Majority baseline: {metrics['majority_baseline']['accuracy']:.3f} accuracy")
    print(f"Accuracy lift:     {metrics['accuracy_delta_vs_majority']:+.3f} vs majority baseline")
    print(f"Dataset SHA-256:   {metrics['dataset_sha256']}")
    print(f"Metrics:           {ROOT / 'reports' / 'model_metrics.json'}")
