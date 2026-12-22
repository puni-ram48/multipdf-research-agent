import html

import streamlit as st


def _pages_label(src: dict) -> str:
    pages = src.get("pages") or ([src["page"]] if src.get("page") else [])
    if not pages:
        return "p.?"
    return f"p.{pages[0]}" if len(pages) == 1 else f"pp.{pages[0]}-{pages[-1]}"


def render_sources(sources: list) -> None:
    if not sources:
        return
    st.markdown("**📌 Sources:**")
    badges = ""
    for i, src in enumerate(sources, start=1):
        label = html.escape(f'S{i} · {src.get("source")} · {_pages_label(src)} · {src.get("section")}')
        badges += (
            '<span style="background-color: #1e3a5f; color: #7ec8e3; padding: 3px 8px; '
            'border-radius: 4px; font-size: 12px; margin: 0 5px 5px 0; display: inline-block;">'
            f"📄 {label}</span>"
        )
    st.markdown(badges, unsafe_allow_html=True)

    with st.expander("Retrieved passages"):
        for i, src in enumerate(sources, start=1):
            st.markdown(f"**[S{i}] {src.get('source')} · {_pages_label(src)} · {src.get('section')}**")
            st.caption(src.get("snippet") or "")


def render_grounding(score) -> None:
    if score is None:
        return
    if score >= 0.75:
        emoji, label, color = "🟢", "High", "#0f1f0f"
    elif score >= 0.45:
        emoji, label, color = "🟡", "Medium", "#1f1800"
    else:
        emoji, label, color = "🔴", "Low: verify the answer manually", "#1f0f0f"
    st.markdown(
        f'<div style="background-color: {color}; border-left: 3px solid #2ecc71; '
        f'padding: 8px 12px; border-radius: 4px; font-size: 13px; margin-top: 8px;">'
        f"{emoji} <strong>Grounding: {score:.0%}</strong> ({label})"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.caption("Heuristic: share of the answer's key words found in the retrieved passages.")


def render_chat_box():
    for turn in st.session_state.get("chat_history", []):
        with st.chat_message("user"):
            st.write(turn["question"])

        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            if turn.get("search_query"):
                st.caption(f"🔎 Searched for: _{turn['search_query']}_")
            render_sources(turn.get("sources", []))
            render_grounding(turn.get("faithfulness_score"))
