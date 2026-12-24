"""Score the saved model once on subjects it has never seen."""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src import config
from src.train import load_split


def evaluate() -> dict:
    """Evaluate on held-out subjects and write the reports."""
    bundle = joblib.load(config.MODEL_PATH)
    _, test_data = load_split()
    truth = test_data["activity"]
    predicted = bundle["pipeline"].predict(test_data[bundle["features"]])
    labels = list(config.ACTIVITIES.values())

    per_subject = {
        str(subject): f1_score(
            truth[test_data["subject"] == subject],
            predicted[(test_data["subject"] == subject).to_numpy()],
            average="macro",
        )
        for subject in config.TEST_SUBJECTS
    }
    metrics = {
        "model": bundle["name"],
        "cv_macro_f1": bundle["cv_macro_f1"],
        "test_accuracy": accuracy_score(truth, predicted),
        "test_macro_f1": f1_score(truth, predicted, average="macro"),
        "test_windows": len(test_data),
        "per_subject_macro_f1": per_subject,
    }

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    report = classification_report(truth, predicted, labels=labels, output_dict=True)
    pd.DataFrame(report).T.to_csv(config.REPORTS_DIR / "classification_report.csv")

    pd.DataFrame(
        confusion_matrix(truth, predicted, labels=labels), index=labels, columns=labels
    ).to_csv(config.REPORTS_DIR / "confusion_matrix.csv")

    figure, axis = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        truth, predicted, labels=labels, xticks_rotation=45, cmap="Blues", ax=axis
    )
    axis.set_title(f"{bundle['name']}: unseen subjects")
    figure.tight_layout()
    figure.savefig(config.REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(figure)

    print(json.dumps(metrics, indent=2))
    print(classification_report(truth, predicted, labels=labels))
    return metrics


if __name__ == "__main__":
    evaluate()