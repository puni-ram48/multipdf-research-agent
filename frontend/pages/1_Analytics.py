"""
Session analytics, computed only from this browser session's real chat turns.
Cross-user analytics (latency, errors, feedback) come from the backend once
tracing/feedback logging is in place.
"""
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Session Analytics", page_icon="📊", layout="wide")

st.title("📊 Session Analytics")
st.caption("Computed from the questions asked in this session. Nothing on this page is sample data.")

history = st.session_state.get("chat_history", [])
if not history:
    st.info("No questions asked yet in this session. Ask something on the main page and come back.")
    st.stop()

scores = [t["faithfulness_score"] for t in history if t.get("faithfulness_score") is not None]
sources = [s for t in history for s in t.get("sources", [])]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Questions", len(history))
col2.metric("Avg. grounding (heuristic)", f"{sum(scores) / len(scores):.0%}" if scores else "n/a")
col3.metric("Avg. sources / answer", f"{len(sources) / len(history):.1f}")
col4.metric("Follow-ups rewritten", sum(1 for t in history if t.get("search_query")))

st.divider()
left, right = st.columns(2)

with left:
    st.subheader("Grounding score per question")
    if scores:
        st.bar_chart(pd.DataFrame(
            {"Grounding (%)": [round(s * 100) for s in scores]},
            index=[f"Q{i + 1}" for i in range(len(scores))],
        ))

with right:
    st.subheader("Retrieved passages by section")
    if sources:
        groups = pd.Series([s.get("section_group") or "Unknown" for s in sources]).value_counts()
        st.bar_chart(groups.rename("Passages"))

st.subheader("Per-question log")
st.dataframe(
    pd.DataFrame([
        {
            "Question": t["question"],
            "Searched for": t.get("search_query") or "",
            "Grounding": t.get("faithfulness_score"),
            "Papers": ", ".join(sorted({s.get("source", "") for s in t.get("sources", [])})),
            "Pages": ", ".join(str(p) for p in sorted({p for s in t.get("sources", []) for p in (s.get("pages") or [])})),
        }
        for t in history
    ]),
    use_container_width=True,
    hide_index=True,
)
