"""Streamlit demo for the wearable activity classifier."""
import json

import joblib
import pandas as pd
import streamlit as st

from src import config

SAMPLES_PATH = config.REPORTS_DIR / "demo_samples.csv"


@st.cache_resource
def load_model() -> dict:
    return joblib.load(config.MODEL_PATH)


st.set_page_config(page_title="Wearable Activity Recognition", layout="wide")
st.title("Wearable Activity Recognition")
st.write(
    "Predicts physical activity from 5-second windows of wrist sensor and "
    "heart-rate data (PAMAP2). Tested on people the model never saw."
)

bundle = load_model()
metrics = json.loads((config.REPORTS_DIR / "metrics.json").read_text())
samples = pd.read_csv(SAMPLES_PATH)

first, second, third = st.columns(3)
first.metric("Model", metrics["model"])
second.metric("Test accuracy", f"{metrics['test_accuracy']:.1%}")
third.metric("Test macro F1", f"{metrics['test_macro_f1']:.3f}")

demo, performance = st.tabs(["Try it", "Performance"])

with demo:
    index = st.selectbox(
        "Pick a recorded window from an unseen person",
        samples.index,
        format_func=lambda i: f"Window {i + 1} (subject {samples.loc[i, 'subject']})",
    )
    row = samples.loc[[index], bundle["features"]]
    prediction = bundle["pipeline"].predict(row)[0]
    actual = samples.loc[index, "activity"]

    left, right = st.columns(2)
    left.metric("Predicted", prediction)
    right.metric("Actual", actual)
    if prediction == actual:
        st.success("Correct prediction")
    else:
        st.error("Wrong prediction")

    probabilities = bundle["pipeline"].predict_proba(row)[0]
    st.subheader("Model confidence")
    st.bar_chart(pd.Series(probabilities, index=bundle["pipeline"].classes_))

with performance:
    st.image(str(config.REPORTS_DIR / "confusion_matrix.png"), width=700)
    st.subheader("Cross-validation comparison")
    st.dataframe(pd.read_csv(config.REPORTS_DIR / "cv_results.csv"), hide_index=True)
    st.caption(
        "Limitations: 8 subjects, lab-style protocol, wrist sensor only. "
        "Sitting and standing are often confused."
    )