"""Charts that explore how the six activities differ."""
import altair as alt
import pandas as pd
import streamlit as st

from src import config

ORDER = list(config.ACTIVITIES.values())
PALETTE = ["#60A5FA", "#A78BFA", "#34D399", "#FF6B35", "#FBBF24", "#F472B6"]


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(config.REPORTS_DIR / name)


def activity_axis() -> alt.Y:
    return alt.Y("activity:N", sort=ORDER, title=None, axis=alt.Axis(labelLimit=200))


def box_chart(data: pd.DataFrame, column: str, title: str, accent: str) -> None:
    chart = (
        alt.Chart(data)
        .mark_boxplot(size=22, color=accent, extent=1.5, outliers=False)
        .encode(
            x=alt.X(f"{column}:Q", title=title, scale=alt.Scale(zero=False)),
            y=activity_axis(),
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")


def ablation_chart(accent: str) -> None:
    table = load_csv("ablation.csv")
    base = alt.Chart(table).encode(
        x=alt.X("cv_macro_f1:Q", title="Macro F1 (cross-validation)",
                scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("setup:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
    )
    bars = base.mark_bar(cornerRadius=6, color=accent)
    labels = base.mark_text(align="left", dx=6, color="#F5F5F4").encode(
        text=alt.Text("cv_macro_f1:Q", format=".2f")
    )
    st.altair_chart((bars + labels).properties(height=280), width="stretch")


def render() -> None:
    data = load_csv("insights.csv")
    accent = st.get_option("theme.primaryColor") or "#FF6B35"

    st.title("Insights")
    st.caption(f"{len(data):,} five-second windows from {data['subject'].nunique()} people.")

    with st.container(border=True):
        st.subheader("Which sensors matter?")
        ablation_chart(accent)
        st.caption(
            "The model was retrained with some sensors removed. A bigger drop means "
            "that sensor contributed more. Test subjects were not used."
        )

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Heart rate")
        box_chart(data, "heart_rate_mean", "Beats per minute", accent)
    with right, st.container(border=True):
        st.subheader("Hand movement")
        box_chart(data, "acc_mag_std", "Variation in acceleration", accent)

    with st.container(border=True):
        st.subheader("Why some activities are easy to tell apart")
        scatter = (
            alt.Chart(data)
            .mark_circle(size=35, opacity=0.55)
            .encode(
                x=alt.X("acc_mag_std:Q", title="Hand movement"),
                y=alt.Y("heart_rate_mean:Q", title="Heart rate",
                        scale=alt.Scale(zero=False)),
                color=alt.Color("activity:N", sort=ORDER, title=None,
                                scale=alt.Scale(domain=ORDER, range=PALETTE)),
                tooltip=["activity", "heart_rate_mean", "acc_mag_std"],
            )
            .properties(height=420)
        )
        st.altair_chart(scatter, width="stretch")
        st.caption("Groups that overlap here are harder for a model to separate.")

    with st.container(border=True):
        st.subheader("Data per activity")
        counts = data["activity"].value_counts().rename_axis("activity").reset_index()
        bars = (
            alt.Chart(counts)
            .mark_bar(cornerRadius=6, color=accent)
            .encode(x=alt.X("count:Q", title="Windows"), y=activity_axis())
            .properties(height=280)
        )
        st.altair_chart(bars, width="stretch")