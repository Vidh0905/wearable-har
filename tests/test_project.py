"""Tests that run without the raw dataset, so they also work in CI."""
import joblib
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from src import config
from src.preprocessing import extract_features, load_subject, windows_from_subject


def make_frame(activity_id: int, rows: int) -> pd.DataFrame:
    rng = np.random.default_rng(config.RANDOM_SEED)
    frame = pd.DataFrame(
        rng.normal(size=(rows, len(config.SIGNALS))), columns=config.SIGNALS
    )
    frame["activity_id"] = activity_id
    return frame


@pytest.fixture(scope="module")
def bundle() -> dict:
    return joblib.load(config.MODEL_PATH)


def test_feature_values():
    window = make_frame(4, config.WINDOW_SIZE)
    window["heart_rate"] = 90.0
    features = extract_features(window)
    assert len(features) == 44
    assert features["heart_rate_mean"] == 90.0
    assert features["heart_rate_std"] == 0.0
    assert all(np.isfinite(value) for value in features.values())


def test_overlapping_windows():
    rows = windows_from_subject(make_frame(4, 1500), subject=101)
    assert len(rows) == 5
    assert {row["activity"] for row in rows} == {"Walking"}


def test_unused_activity_is_skipped():
    assert windows_from_subject(make_frame(0, 1500), subject=101) == []


def test_windows_do_not_cross_activities():
    frame = pd.concat([make_frame(4, 400), make_frame(5, 400)], ignore_index=True)
    assert windows_from_subject(frame, subject=101) == []


def test_missing_sensor_data_is_skipped():
    frame = make_frame(4, 1500)
    frame["heart_rate"] = np.nan
    assert windows_from_subject(frame, subject=101) == []


def test_model_matches_feature_code(bundle):
    window = make_frame(4, config.WINDOW_SIZE)
    assert bundle["features"] == list(extract_features(window))


def test_demo_samples_come_from_unseen_subjects(bundle):
    samples = pd.read_csv(config.REPORTS_DIR / "demo_samples.csv")
    assert set(samples["subject"]) <= set(config.TEST_SUBJECTS)
    predicted = bundle["pipeline"].predict(samples[bundle["features"]])
    assert set(predicted) <= set(config.ACTIVITIES.values())


@pytest.mark.parametrize(
    "page", ["Overview", "Try it", "Performance", "How it works", "Insights"]
)
def test_every_page_runs(page):
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.button(key=f"nav_{page}").click().run()
    assert not app.exception


def test_load_subject_reads_columns_and_fills_heart_rate(tmp_path):
    path = tmp_path / "subject101.dat"
    rows = [["0"] * 13, ["0"] * 13]
    rows[0][2], rows[1][2] = "90", "NaN"
    path.write_text("\n".join(" ".join(row) for row in rows))
    frame = load_subject(path)
    assert list(frame.columns) == list(config.COLUMNS.values())
    assert list(frame["heart_rate"]) == [90, 90]


def test_how_it_works_runs_without_knn(bundle, tmp_path, monkeypatch):
    samples = pd.read_csv(config.REPORTS_DIR / "demo_samples.csv")
    pipeline = Pipeline([("model", GaussianNB())])
    pipeline.fit(samples[bundle["features"]], samples["activity"])
    path = tmp_path / "model.joblib"
    joblib.dump({**bundle, "name": "Gaussian NB", "pipeline": pipeline}, path)
    monkeypatch.setattr(config, "MODEL_PATH", path)
    st.cache_resource.clear()
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.button(key="nav_How it works").click().run()
    assert not app.exception
    st.cache_resource.clear()


def test_show_only_mistakes():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.button(key="nav_Try it").click().run()
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert app.error