"""Streamlit dashboard for the wearable activity classifier."""
import json

import altair as alt
import joblib
import pandas as pd
import streamlit as st

import home
import insights
from src import config

PAGES = {
    "Overview": ":material/dashboard:",
    "Try it": ":material/play_circle:",
    "Performance": ":material/monitoring:",
    "How it works": ":material/account_tree:",
    "Insights": ":material/insights:",
}
ACCENT, MUTED, TEXT = "#FF6B35", "#3A3A3A", "#F5F5F4"

STYLE = """
<style>
.stApp {background: radial-gradient(900px 500px at 85% -10%, #24140D 0%, #0E0E0E 60%);}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1150px; padding-top: 3.5rem;}

/* Hamburger icon for opening and closing the sidebar */
[data-testid="stSidebarCollapseButton"] {visibility: visible;}
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] {display: none;}
[data-testid="stSidebarCollapseButton"] button::before,
[data-testid="stExpandSidebarButton"]::before {content: "\\2630"; font-size: 1.4rem;}

[data-testid="stSidebar"] button {justify-content: flex-start; border: 0;
    padding: .7rem 1rem; font-weight: 600;}
[data-testid="stSidebar"] button > div {justify-content: flex-start;}
[data-testid="stSidebar"] button[kind="primary"] {color: #1C0A02;}

.brand {font-size: 1.35rem; font-weight: 800; margin-bottom: 1rem;}
.brand span {color: #FF6B35;}
[data-testid="stMetric"] {background: #171717; padding: 1.2rem;}
[data-testid="stMetricValue"] {color: #FF8F66; font-weight: 800;}
</style>
"""


@st.cache_resource
def load_model() -> dict:
    return joblib.load(config.MODEL_PATH)


@st.cache_data
def load_reports() -> tuple:
    folder = config.REPORTS_DIR
    metrics = json.loads((folder / "metrics.json").read_text())
    samples = pd.read_csv(folder / "demo_samples.csv")
    report = pd.read_csv(folder / "classification_report.csv", index_col=0)
    comparison = pd.read_csv(folder / "cv_results.csv")
    matrix = pd.read_csv(folder / "confusion_matrix.csv", index_col=0)
    signals = pd.read_csv(folder / "demo_signals.csv")
    return metrics, samples, report, comparison, matrix, signals


def bar_chart(names, values, highlight: str | None = None) -> None:
    """Horizontal percentage bars with value labels."""
    data = pd.DataFrame({"name": list(names), "value": list(values)})
    color = alt.value(ACCENT)
    if highlight:
        color = alt.condition(
            alt.datum.name == highlight, alt.value(ACCENT), alt.value(MUTED)
        )
    base = alt.Chart(data).encode(
        x=alt.X("value:Q", axis=None, scale=alt.Scale(domain=[0, 1.15])),
        y=alt.Y("name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
    )
    bars = base.mark_bar(cornerRadius=8, height=22).encode(color=color)
    labels = base.mark_text(align="left", dx=8, color=TEXT).encode(
        text=alt.Text("value:Q", format=".0%")
    )
    st.altair_chart((bars + labels).properties(height=270), width="stretch")


def signal_chart(data: pd.DataFrame, column: str, title: str, top: float) -> None:
    """Line chart of one raw signal, with the y-axis running from 0 to top."""
    chart = (
        alt.Chart(data)
        .mark_line(color=ACCENT, strokeWidth=2)
        .encode(
            x=alt.X("second:Q", title="Seconds"),
            y=alt.Y(f"{column}:Q", title=None, scale=alt.Scale(domain=[0, top])),
        )
        .properties(height=220, title=title)
    )
    st.altair_chart(chart, width="stretch")


def heatmap(matrix: pd.DataFrame) -> None:
    """Confusion matrix coloured by the share of each real activity."""
    share = matrix.div(matrix.sum(axis=1), axis=0)
    data = matrix.rename_axis("actual").reset_index().melt(
        "actual", var_name="predicted", value_name="count"
    )
    data["share"] = [share.loc[a, p] for a, p in zip(data["actual"], data["predicted"])]
    order = list(matrix.index)
    base = alt.Chart(data).encode(
        x=alt.X("predicted:N", sort=order, title="Model said",
                axis=alt.Axis(labelAngle=-35, labelLimit=200)),
        y=alt.Y("actual:N", sort=order, title="Really was",
                axis=alt.Axis(labelLimit=200)),
    )
    cells = base.mark_rect(cornerRadius=6).encode(
        color=alt.Color("share:Q", legend=None,
                        scale=alt.Scale(range=["#171717", ACCENT]))
    )
    numbers = base.mark_text(fontSize=13, fontWeight="bold").encode(
        text="count:Q",
        color=alt.condition(alt.datum.share > 0.5, alt.value("#1C0A02"), alt.value(TEXT)),
    )
    chart = (cells + numbers).encode(
        tooltip=[
            alt.Tooltip("actual:N", title="Really was"),
            alt.Tooltip("predicted:N", title="Model said"),
            alt.Tooltip("count:Q", title="Windows"),
            alt.Tooltip("share:Q", title="Share", format=".0%"),
        ]
    )
    st.altair_chart(chart.properties(height=430), width="stretch")


def go_to(name: str) -> None:
    st.session_state.page = name


st.set_page_config(page_title="ActiveSense", page_icon=":material/watch:",
                   layout="wide", initial_sidebar_state="expanded")
st.html(STYLE)
st.session_state.setdefault("page", "Overview")

bundle = load_model()
metrics, samples, report, comparison, matrix, signals = load_reports()
samples["predicted"] = bundle["pipeline"].predict(samples[bundle["features"]])
samples["correct"] = samples["predicted"] == samples["activity"]
activities = list(config.ACTIVITIES.values())

with st.sidebar:
    st.html('<div class="brand">Active<span>Sense</span></div>')
    for name, icon in PAGES.items():
        st.button(
            name, key=f"nav_{name}", icon=icon, width="stretch",
            type="primary" if st.session_state.page == name else "tertiary",
            on_click=go_to, args=(name,),
        )
    st.divider()
    st.caption("Activity recognition from wrist movement and heart rate. PAMAP2 data.")


def overview() -> None:
    home.render(metrics, go_to)


def mixed_order(choices: pd.DataFrame) -> pd.DataFrame:
    """Shuffle recordings the same way every time, opening on a correct one."""
    shuffled = choices.sample(frac=1, random_state=7)
    opener = shuffled.index[shuffled["correct"]][:1]
    return pd.concat([shuffled.loc[opener], shuffled.drop(opener)])


def try_it() -> None:
    st.title("Try it")
    st.caption(
        f"Real recordings from people the model never saw. It gets "
        f"{samples['correct'].sum()} of these {len(samples)} right. There are equal "
        "numbers of each activity, so this differs from the test score."
    )
    with st.container(border=True):
        mistakes_only = st.toggle("Show only mistakes")
        pool = samples[~samples["correct"]] if mistakes_only else samples
        options = [name for name in activities if name in set(pool["activity"])]
        activity = st.radio(
            "What was the person really doing?", options,
            index=options.index("Walking") if "Walking" in options else 0,
            horizontal=True,
        )
        choices = mixed_order(pool[pool["activity"] == activity])
        number = st.selectbox(
            "Recording", range(1, len(choices) + 1), key=f"{activity}-{mistakes_only}"
        )

    row = choices.iloc[[number - 1]]
    record = row.iloc[0]
    if record["correct"]:
        st.success(f"Model says **{record['predicted']}**. Correct.",
                   icon=":material/check_circle:")
    else:
        st.error(f"Model says **{record['predicted']}**. It was {activity}.",
                 icon=":material/cancel:")

    readings, votes = st.columns([1, 2])
    with readings:
        st.metric("Heart rate", f"{record['heart_rate_mean']:.0f} bpm", border=True)
        st.metric("Hand movement", f"{record['acc_mag_std']:.1f}", border=True,
                  help="How much acceleration changed. Higher means more motion.")
    with votes, st.container(border=True):
        st.write("**How strongly the model leans to each activity**")
        shares = bundle["pipeline"].predict_proba(row[bundle["features"]])[0]
        bar_chart(bundle["pipeline"].classes_, shares, highlight=record["predicted"])

    with st.container(border=True):
        st.write("**What the wrist sensor recorded in these 5 seconds**")
        window = signals[signals["sample"] == row.index[0]]
        zoom = st.toggle("Zoom to this recording")
        source = window if zoom else signals
        left, right = st.columns(2)
        with left:
            signal_chart(window, "movement", "Acceleration", source["movement"].max())
        with right:
            signal_chart(window, "rotation", "Rotation", source["rotation"].max())
        st.caption(
            "Without zoom, all recordings share one scale, so gentle movement looks "
            "almost flat. With zoom, compare the shape, not the height."
        )


def performance() -> None:
    st.title("Performance")
    first, second, third = st.columns(3)
    first.metric("Test accuracy", f"{metrics['test_accuracy']:.1%}", border=True)
    second.metric("Test macro F1", f"{metrics['test_macro_f1']:.3f}", border=True)
    third.metric("Cross-validation F1", f"{metrics['cv_macro_f1']:.3f}", border=True)
    with st.container(border=True):
        st.subheader("Where it gets confused")
        heatmap(matrix)
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Models compared")
        st.caption("Cross-validation macro F1")
        bar_chart(comparison["model"], comparison["cv_macro_f1"], highlight=bundle["name"])
    with right, st.container(border=True):
        st.subheader("Score per activity")
        st.dataframe(
            report.loc[activities, ["precision", "recall", "f1-score"]].round(2),
            width="stretch",
        )


def how_it_works() -> None:
    st.title("How it works")
    model = bundle["pipeline"].named_steps["model"]
    neighbours = getattr(model, "n_neighbors", None)
    compare = (
        f"The model finds the {neighbours} most similar past examples."
        if neighbours
        else "The model compares them with patterns learned from past examples."
    )
    steps = [
        (":material/sensors: Sense", "A wrist sensor records movement and heart rate."),
        (":material/calculate: Summarise", "Each 5 seconds becomes 44 numbers."),
        (":material/search: Compare", compare),
        (":material/how_to_vote: Decide", "The activity with the most support wins."),
    ]
    for column, (title, text) in zip(st.columns(4), steps):
        with column.container(border=True, height=220):
            st.subheader(title)
            st.write(text)
    st.warning(
        "Only 8 people, recorded under set instructions. Knows six activities only. "
        "Does not read a live watch. Not a medical tool."
    )


views = dict(zip(PAGES, [overview, try_it, performance, how_it_works, insights.render]))
views[st.session_state.page]()