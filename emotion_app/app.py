"""
app.py
------
AI Emotion Detection and Sentiment Intelligence System
Main Streamlit application entry point.

Run with:  streamlit run app.py
"""

import json
from datetime import datetime, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import database as db
from utils.emotion_model import classify_emotion, get_recommendation, get_emoji
from utils.data_structures import (
    EmotionQueue, InteractionStack, build_default_emotion_trie,
    top_k_emotions, build_emotion_hierarchy, get_emotion_category,
    EmotionGraph,
)

# ----------------------------------------------------------------------
# Page config & DB init
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="AI Emotion Detection System",
    page_icon="🧠",
    layout="wide",
)

db.init_db()

# ----------------------------------------------------------------------
# Session state initialization
# ----------------------------------------------------------------------
if "user" not in st.session_state:
    st.session_state.user = None
if "recent_queue" not in st.session_state:
    st.session_state.recent_queue = EmotionQueue(max_size=10)
if "interaction_stack" not in st.session_state:
    st.session_state.interaction_stack = InteractionStack()
if "trie" not in st.session_state:
    st.session_state.trie = build_default_emotion_trie()
if "emotion_tree" not in st.session_state:
    st.session_state.emotion_tree = build_emotion_hierarchy()


# ----------------------------------------------------------------------
# Auth screens
# ----------------------------------------------------------------------
def render_auth():
    st.title("🧠 AI Emotion Detection & Sentiment Intelligence System")
    st.caption("Detect emotions from text using free, open-source AI models.")

    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", use_container_width=True)
            if submitted:
                user = db.authenticate_user(username, password)
                if user:
                    st.session_state.user = user
                    st.success(f"Welcome back, {user['username']}!")
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

    with tab_register:
        with st.form("register_form"):
            new_username = st.text_input("Choose a username")
            new_password = st.text_input("Choose a password", type="password")
            confirm_password = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Register", use_container_width=True)
            if submitted:
                if new_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = db.register_user(new_username, new_password)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)


# ----------------------------------------------------------------------
# Sidebar (post-login)
# ----------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown(f"### 👤 {st.session_state.user['username']}")
        page = st.radio(
            "Navigate",
            ["🔍 Detect Emotion", "📜 History", "📊 Dashboard", "🕸️ Emotion Graph", "⚙️ Settings"],
            label_visibility="collapsed",
        )
        st.divider()
        if st.button("Logout", use_container_width=True):
            st.session_state.user = None
            st.session_state.recent_queue = EmotionQueue(max_size=10)
            st.session_state.interaction_stack = InteractionStack()
            st.rerun()
        return page


# ----------------------------------------------------------------------
# Page: Detect Emotion
# ----------------------------------------------------------------------
def render_detect_page():
    st.header("🔍 Detect Emotion From Text")
    st.write("Enter a sentence or paragraph describing how you feel, or any text you'd like analyzed.")

    user_id = st.session_state.user["user_id"]

    text_input = st.text_area("Your text", height=120,
                               placeholder="e.g. I just got promoted at work and I can't stop smiling!")

    col1, col2 = st.columns([1, 5])
    with col1:
        analyze_clicked = st.button("Analyze Emotion", type="primary", use_container_width=True)
    with col2:
        undo_clicked = st.button("↩️ Undo Last", use_container_width=True)

    if undo_clicked:
        last = st.session_state.interaction_stack.pop()
        if last:
            st.info(f"Undid last interaction: \"{last['text'][:50]}...\" → {last['emotion']}")
        else:
            st.warning("Nothing to undo.")

    if analyze_clicked:
        if not text_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing emotion..."):
                emotion, confidence, all_scores = classify_emotion(text_input)

                # Keyword trie scan (explainability signal)
                keyword_hits = st.session_state.trie.scan_text(text_input)

                # Persist to DB
                db.save_prediction(
                    user_id, text_input, emotion, confidence, json.dumps(all_scores)
                )

                # Track transition graph (previous emotion -> this emotion)
                last_emotion = db.get_last_emotion(user_id)
                # get_last_emotion now includes the one we just inserted, so
                # fetch history to get the prior one explicitly
                history = db.get_user_history(user_id, limit=2)
                if len(history) == 2:
                    db.record_transition(user_id, history[1]["detected_emotion"], emotion)

                # Update in-memory DSA structures
                record = {"text": text_input, "emotion": emotion,
                          "confidence": confidence, "time": datetime.now().strftime("%H:%M:%S")}
                st.session_state.recent_queue.enqueue(record)
                st.session_state.interaction_stack.push(record)

            category = get_emotion_category(st.session_state.emotion_tree, emotion)
            emoji = get_emoji(emotion)

            st.success("Analysis complete!")
            c1, c2, c3 = st.columns(3)
            c1.metric("Detected Emotion", f"{emoji} {emotion}")
            c2.metric("Confidence", f"{confidence*100:.1f}%")
            c3.metric("Category", category)

            # Full score breakdown
            st.subheader("Confidence Breakdown")
            score_df = pd.DataFrame(
                sorted(all_scores.items(), key=lambda kv: -kv[1]),
                columns=["Emotion", "Score"],
            )
            fig = px.bar(score_df, x="Emotion", y="Score", color="Emotion",
                         text_auto=".1%", range_y=[0, 1])
            fig.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig, use_container_width=True)

            if keyword_hits:
                st.caption(f"🔤 Keyword signals detected: {', '.join(f'{w} → {e}' for w, e in keyword_hits.items())}")

            # Recommendations
            st.subheader(f"💡 Suggestions for '{emotion}'")
            for tip in get_recommendation(emotion):
                st.markdown(f"- {tip}")

    # Recent queue display
    st.divider()
    st.subheader("🕒 Recent Predictions (this session)")
    recent = st.session_state.recent_queue.to_list()
    if recent:
        for r in reversed(recent):
            st.write(f"**{r['time']}** — {get_emoji(r['emotion'])} {r['emotion']} "
                      f"({r['confidence']*100:.1f}%) — _{r['text'][:60]}{'...' if len(r['text'])>60 else ''}_")
    else:
        st.caption("No predictions yet this session.")


# ----------------------------------------------------------------------
# Page: History
# ----------------------------------------------------------------------
def render_history_page():
    st.header("📜 Emotion History")
    user_id = st.session_state.user["user_id"]
    history = db.get_user_history(user_id)

    if not history:
        st.info("No history yet. Go analyze some text!")
        return

    df = pd.DataFrame(history)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp", ascending=False)

    st.dataframe(
        df[["timestamp", "input_text", "detected_emotion", "confidence"]].rename(
            columns={"timestamp": "Time", "input_text": "Text",
                     "detected_emotion": "Emotion", "confidence": "Confidence"}
        ),
        use_container_width=True,
        height=400,
    )

    col1, col2 = st.columns(2)
    with col1:
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Export History as CSV", csv, "emotion_history.csv", "text/csv")
    with col2:
        if st.button("🗑️ Clear My History", type="secondary"):
            db.clear_user_history(user_id)
            st.success("History cleared.")
            st.rerun()


# ----------------------------------------------------------------------
# Page: Dashboard
# ----------------------------------------------------------------------
def render_dashboard_page():
    st.header("📊 AI Dashboard")
    user_id = st.session_state.user["user_id"]
    history = db.get_user_history(user_id)

    if not history:
        st.info("No data yet. Analyze some text first to populate your dashboard.")
        return

    df = pd.DataFrame(history)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date

    emotion_counts = df["detected_emotion"].value_counts().to_dict()
    top3 = top_k_emotions(emotion_counts, k=3)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Predictions", len(df))
    c2.metric("Most Detected Emotion", f"{get_emoji(top3[0][0])} {top3[0][0]}" if top3 else "N/A")
    c3.metric("Avg. Confidence", f"{df['confidence'].mean()*100:.1f}%")
    c4.metric("Unique Emotions Seen", df["detected_emotion"].nunique())

    st.subheader("🏆 Top Emotions (Heap-based ranking)")
    top_df = pd.DataFrame(top_k_emotions(emotion_counts, k=len(emotion_counts)),
                           columns=["Emotion", "Count"])
    fig_top = px.bar(top_df, x="Emotion", y="Count", color="Emotion", text_auto=True)
    fig_top.update_layout(showlegend=False, height=350)
    st.plotly_chart(fig_top, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Emotion Distribution")
        fig_pie = px.pie(df, names="detected_emotion", title="Overall Distribution")
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.subheader("Daily Emotion Trend")
        daily = df.groupby(["date", "detected_emotion"]).size().reset_index(name="count")
        fig_line = px.line(daily, x="date", y="count", color="detected_emotion", markers=True)
        st.plotly_chart(fig_line, use_container_width=True)

    st.subheader("📅 Monthly Analysis")
    df["month"] = df["timestamp"].dt.to_period("M").astype(str)
    monthly = df.groupby(["month", "detected_emotion"]).size().reset_index(name="count")
    fig_month = px.bar(monthly, x="month", y="count", color="detected_emotion", barmode="stack")
    st.plotly_chart(fig_month, use_container_width=True)


# ----------------------------------------------------------------------
# Page: Emotion Graph
# ----------------------------------------------------------------------
def render_graph_page():
    st.header("🕸️ Emotion Relationship Graph")
    st.caption("Shows how your emotions transition from one prediction to the next "
               "(directed graph, edge weight = number of times that transition occurred).")

    user_id = st.session_state.user["user_id"]
    edges = db.get_transition_graph(user_id)

    if not edges:
        st.info("Not enough data yet. Make at least two predictions to see transitions.")
        return

    graph = EmotionGraph()
    for e in edges:
        graph.add_edge(e["from_emotion"], e["to_emotion"], e["weight"])

    edge_list = graph.to_edge_list()
    df_edges = pd.DataFrame(edge_list, columns=["From", "To", "Weight"])
    st.dataframe(df_edges, use_container_width=True)

    # Build a simple network visualization with plotly
    nodes = sorted(set(df_edges["From"]) | set(df_edges["To"]))
    node_idx = {n: i for i, n in enumerate(nodes)}
    angle_step = 360 / max(len(nodes), 1)
    import math
    positions = {
        n: (math.cos(math.radians(i * angle_step)), math.sin(math.radians(i * angle_step)))
        for i, n in enumerate(nodes)
    }

    fig = go.Figure()
    for _, row in df_edges.iterrows():
        x0, y0 = positions[row["From"]]
        x1, y1 = positions[row["To"]]
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines",
            line=dict(width=min(1 + row["Weight"], 8), color="rgba(100,100,220,0.5)"),
            hoverinfo="text", text=f"{row['From']} → {row['To']} (x{row['Weight']})",
            showlegend=False,
        ))
    for n, (x, y) in positions.items():
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text", text=[f"{get_emoji(n)} {n}"],
            textposition="top center", marker=dict(size=25, color="lightblue"),
            showlegend=False,
        ))
    fig.update_layout(height=500, xaxis=dict(visible=False), yaxis=dict(visible=False))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🔮 Predicted Next Emotion")
    last_emotion = db.get_last_emotion(user_id)
    if last_emotion:
        prediction = graph.most_likely_next(last_emotion)
        if prediction:
            st.success(f"Based on your history, after **{last_emotion}** you tend to feel **{prediction}** next.")
        else:
            st.info("Not enough transition data from your current emotion yet.")


# ----------------------------------------------------------------------
# Page: Settings
# ----------------------------------------------------------------------
def render_settings_page():
    st.header("⚙️ Settings")
    st.write(f"**Username:** {st.session_state.user['username']}")
    st.write(f"**Account created:** {st.session_state.user.get('created_at', 'N/A')}")

    st.divider()
    st.subheader("About this System")
    st.markdown("""
    This AI Emotion Detection & Sentiment Intelligence System uses:
    - **Model**: `j-hartmann/emotion-english-distilroberta-base` (free, HuggingFace, runs locally/CPU)
    - **Database**: SQLite (local file, no external server needed)
    - **DSA structures implemented**: Queue (recent history), Stack (undo),
      Trie (keyword scan), Heap (top-k emotions), Tree (emotion hierarchy),
      Graph (emotion transitions)
    """)


# ----------------------------------------------------------------------
# Main router
# ----------------------------------------------------------------------
def main():
    if st.session_state.user is None:
        render_auth()
        return

    page = render_sidebar()

    if page == "🔍 Detect Emotion":
        render_detect_page()
    elif page == "📜 History":
        render_history_page()
    elif page == "📊 Dashboard":
        render_dashboard_page()
    elif page == "🕸️ Emotion Graph":
        render_graph_page()
    elif page == "⚙️ Settings":
        render_settings_page()


if __name__ == "__main__":
    main()
