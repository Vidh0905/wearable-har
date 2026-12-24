"""Landing page of the dashboard."""
import streamlit as st

STYLE = """
<style>
.lead {border: 1px solid #2A2A2A; border-radius: 24px; padding: 2.8rem 2.5rem;
    background: radial-gradient(600px 300px at 90% 0%, rgba(255,107,53,.28), transparent 70%),
    linear-gradient(135deg, #22130D, #121212 65%);}
.lead h1 {font-size: clamp(1.9rem, 4vw, 3rem); font-weight: 800; line-height: 1.15;
    padding: 0 0 1rem 0;}
.lead h1 span {color: #FF6B35;}
.lead p {color: #C9C6C2; font-size: 1.1rem; line-height: 1.7; max-width: 640px; margin: 0;}
.grid {display: grid; gap: 1rem; margin-top: 1rem;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));}
.card {background: #171717; border: 1px solid #2A2A2A; border-radius: 16px; padding: 1.3rem;}
.card b {display: block; color: #FF8F66; margin-bottom: .4rem;}
.card p {color: #B5B3B0; margin: 0; line-height: 1.6;}
</style>
"""


def render(metrics, report, activities, bar_chart, go_to) -> None:
    st.html(STYLE)
    st.html(
        '<div class="lead"><h1>Your wrist knows <span>what you are doing.</span></h1>'
        "<p>ActiveSense looks at 5 seconds of hand movement and heart rate, then "
        "guesses whether you are sitting, standing, walking, running or using "
        "stairs. It was right "
        f"<b>{metrics['test_accuracy']:.0%} of the time</b> on people it had "
        "never seen.</p></div>"
    )
    first, second, _ = st.columns([1, 1, 2])
    first.button("Try it yourself", type="primary", width="stretch",
                 icon=":material/play_arrow:", on_click=go_to, args=("Try it",))
    second.button("See the results", width="stretch",
                  icon=":material/monitoring:", on_click=go_to, args=("Performance",))

    steps = [
        ("1. Sense", "A wrist sensor records movement and heart rate."),
        ("2. Summarise", "Each 5 seconds is turned into 44 numbers."),
        ("3. Recognise", "The model compares them with past examples and picks "
         "the closest activity."),
    ]
    body = "".join(
        f'<div class="card"><b>{title}</b><p>{text}</p></div>' for title, text in steps
    )
    st.html(f'<div class="grid">{body}</div>')
    st.caption(
        "A learning project using recorded data. It does not connect to a live watch "
        "and is not a medical tool."
    )