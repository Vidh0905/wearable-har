"""Test on every person in turn, choosing the model from the others only."""
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.train import candidates


def run() -> pd.DataFrame:
    data = pd.read_csv(config.PROCESSED_PATH)
    results = []

    for subject in sorted(data["subject"].unique()):
        train = data[data["subject"] != subject]
        test = data[data["subject"] == subject]
        features = train.drop(columns=["subject", "activity"])
        groups = train["subject"]

        best = None
        for name, (model, grid) in candidates().items():
            search = GridSearchCV(
                Pipeline([("scaler", StandardScaler()), ("model", model)]),
                grid,
                cv=GroupKFold(n_splits=groups.nunique()),
                scoring="f1_macro",
                n_jobs=-1,
            )
            search.fit(features, train["activity"], groups=groups)
            if best is None or search.best_score_ > best[1].best_score_:
                best = (name, search)

        truth = test["activity"]
        predicted = best[1].predict(test[features.columns])
        row = {
            "subject": subject,
            "model": best[0],
            "activities": truth.nunique(),
            "accuracy": accuracy_score(truth, predicted),
            # Score only the activities this person actually performed
            "macro_f1": f1_score(
                truth, predicted, labels=sorted(truth.unique()), average="macro"
            ),
        }
        print(row)
        results.append(row)

    table = pd.DataFrame(results)
    table.to_csv(config.REPORTS_DIR / "loso.csv", index=False)
    print("\nMean:", table[["accuracy", "macro_f1"]].mean().round(3).to_dict())
    print("Std:", table[["accuracy", "macro_f1"]].std().round(3).to_dict())
    return table


if __name__ == "__main__":
    run()