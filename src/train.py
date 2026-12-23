"""Select a model with subject-wise cross-validation and save it."""
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config


def candidates() -> dict:
    """Models to compare, each with its hyperparameter grid."""
    seed = config.RANDOM_SEED
    return {
        "Gaussian NB": (GaussianNB(), {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=5000),
            {"model__C": [0.01, 0.1, 1]},
        ),
        "KNN": (KNeighborsClassifier(), {"model__n_neighbors": [5, 11, 21]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=seed),
            {"model__max_depth": [8, 16, None], "model__min_samples_leaf": [1, 5]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=seed),
            {"model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 6]},
        ),
    }


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split windows into training and held-out subjects."""
    data = pd.read_csv(config.PROCESSED_PATH)
    is_test = data["subject"].isin(config.TEST_SUBJECTS)
    return data[~is_test], data[is_test]


def train() -> pd.DataFrame:
    """Compare all candidates on training subjects only."""
    train_data, _ = load_split()
    features = train_data.drop(columns=["subject", "activity"])
    labels = train_data["activity"]
    groups = train_data["subject"]
    folds = GroupKFold(n_splits=groups.nunique())

    results, best = [], None
    for name, (model, grid) in candidates().items():
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", model)])
        search = GridSearchCV(
            pipeline, grid, cv=folds, scoring="f1_macro", n_jobs=-1
        )
        search.fit(features, labels, groups=groups)

        std = search.cv_results_["std_test_score"][search.best_index_]
        results.append(
            {
                "model": name,
                "cv_macro_f1": search.best_score_,
                "cv_std": std,
                "params": str(search.best_params_),
            }
        )
        print(f"{name}: {search.best_score_:.3f} +/- {std:.3f}")

        if best is None or search.best_score_ > best[1].best_score_:
            best = (name, search)

    table = pd.DataFrame(results).sort_values("cv_macro_f1", ascending=False)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.REPORTS_DIR / "cv_results.csv", index=False)

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "name": best[0],
            "pipeline": best[1].best_estimator_,
            "features": list(features.columns),
            "cv_macro_f1": best[1].best_score_,
        },
        config.MODEL_PATH,
        compress=3,
    )
    print(f"\nBest: {best[0]} -> {config.MODEL_PATH}")
    return table


if __name__ == "__main__":
    train()