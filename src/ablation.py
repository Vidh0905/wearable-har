"""Measure how much each sensor contributes, using training subjects only."""
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, cross_val_score

from src import config
from src.train import load_split

SETUPS = {
    "All sensors": ("heart_rate_", "acc_", "gyro_"),
    "Without heart rate": ("acc_", "gyro_"),
    "Without gyroscope": ("heart_rate_", "acc_"),
    "Without accelerometer": ("heart_rate_", "gyro_"),
    "Accelerometer only": ("acc_",),
    "Heart rate only": ("heart_rate_",),
}


def run() -> pd.DataFrame:
    bundle = joblib.load(config.MODEL_PATH)
    train_data, _ = load_split()
    groups = train_data["subject"]
    folds = GroupKFold(n_splits=groups.nunique())

    results = []
    for name, prefixes in SETUPS.items():
        columns = [c for c in bundle["features"] if c.startswith(prefixes)]
        scores = cross_val_score(
            clone(bundle["pipeline"]),
            train_data[columns],
            train_data["activity"],
            groups=groups,
            cv=folds,
            scoring="f1_macro",
        )
        results.append(
            {
                "setup": name,
                "features": len(columns),
                "cv_macro_f1": scores.mean(),
                "cv_std": scores.std(),
            }
        )

    table = pd.DataFrame(results)
    table.to_csv(config.REPORTS_DIR / "ablation.csv", index=False)
    print(table.round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    run()