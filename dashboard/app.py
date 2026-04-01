"""
Streamlit Dashboard — real-time agent trace viewer, eval scorecards, aggregate charts.
"""
import json
import time
import requests
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

API_URL = "http://localhost:8000"

# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="MASIS Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;800&family=Space+Grotesk:wght@400;600;700&display=swap');
    .stApp { background: #0a0a0f; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #00ff8833;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    .metric-value { font-size: 2.2rem; font-weight: 800; color: #00ff88; font-family: 'JetBrains Mono'; }
    .metric-label { font-size: 0.8rem; color: #888; text-transform: uppercase; letter-spacing: 0.1em; }
    .agent-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        font-family: 'JetBrains Mono';
    }
    .agent-triage { background: #ff644422; color: #ff6444; border: 1px solid #ff644444; }
    .agent-retrieval { background: #00ccff22; color: #00ccff; border: 1px solid #00ccff44; }
    .agent-drafter { background: #ffaa0022; color: #ffaa00; border: 1px solid #ffaa0044; }
    .agent-eval { background: #00ff8822; color: #00ff88; border: 1px solid #00ff8844; }
    .pass-badge { background: #00ff8822; color: #00ff88; padding: 0.2rem 0.6rem; border-radius: 8px; }
    .fail-badge { background: #ff446622; color: #ff4466; padding: 0.2rem 0.6rem; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


def metric_card(value, label, color="#00ff88"):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:{color}">{value}</div>
        <div class="metric-label">{label}</div>
    </div>""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ MASIS")
    st.markdown("*Multi-Agent Support Intelligence*")
    st.divider()
    page = st.radio("Navigation", ["🎫 Process Ticket", "📊 Eval Dashboard", "🔍 Trace Explorer", "❤️ Health"], label_visibility="collapsed")
    st.divider()
    st.caption("Built with LangGraph · ChromaDB · RAGAS")


# ── Process Ticket Page ───────────────────────────────────
if page == "🎫 Process Ticket":
    st.markdown("# 🎫 Process Support Ticket")
    st.markdown("Submit a customer support ticket and watch the 4-agent pipeline in action.")

    col1, col2 = st.columns([2, 1])
    with col1:
        ticket_text = st.text_area("Ticket Content", height=150,
            placeholder="e.g. I was charged twice for my subscription last month. Order #12345.")
    with col2:
        channel = st.selectbox("Channel", ["api", "email", "chat", "phone", "social"])
        customer_id = st.text_input("Customer ID (optional)")

    if st.button("⚡ Process Ticket", type="primary", use_container_width=True):
        if not ticket_text.strip():
            st.warning("Please enter ticket text.")
        else:
            with st.spinner("Running agent pipeline..."):
                try:
                    resp = requests.post(f"{API_URL}/tickets/process", json={
                        "text": ticket_text, "channel": channel, "customer_id": customer_id or None,
                    }, timeout=60)
                    result = resp.json()
                except Exception as e:
                    st.error(f"API connection failed: {e}")
                    st.info("Make sure the API server is running: `python -m api.main`")
                    st.stop()

            # Agent Pipeline Trace
            st.markdown("---")
            st.markdown("### 🔗 Agent Pipeline Trace")
            agents_col = st.columns(4)
            agent_names = ["Triage", "Retrieval", "Drafter", "Eval"]
            agent_classes = ["triage", "retrieval", "drafter", "eval"]
            for i, (col, name, cls) in enumerate(zip(agents_col, agent_names, agent_classes)):
                with col:
                    latency = result.get("latency_ms", {}).get(cls.replace("drafter","drafter"), 0)
                    st.markdown(f'<span class="agent-badge agent-{cls}">{name}</span> <small>{latency:.0f}ms</small>', unsafe_allow_html=True)

            # Results
            st.markdown("---")
            col_t, col_r = st.columns(2)

            with col_t:
                st.markdown("### 🏷️ Triage Result")
                triage = result.get("triage")
                if triage:
                    st.json(triage)

            with col_r:
                st.markdown("### 📊 Evaluation Scorecard")
                ev = result.get("evaluation")
                if ev:
                    scores = ev.get("scores", {})
                    passed = ev.get("passed", False)
                    badge = "pass-badge" if passed else "fail-badge"
                    st.markdown(f'<span class="{badge}">{"✓ PASSED" if passed else "✗ FAILED"}</span>', unsafe_allow_html=True)

                    fig = go.Figure(go.Scatterpolar(
                        r=[scores.get("faithfulness",0), scores.get("answer_relevancy",0),
                           scores.get("context_recall",0), scores.get("context_precision",0),
                           scores.get("resolution_actionability",0)],
                        theta=["Faithfulness","Relevancy","Recall","Precision","Actionability"],
                        fill="toself", fillcolor="rgba(0,255,136,0.15)",
                        line=dict(color="#00ff88", width=2),
                    ))
                    fig.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0,1], gridcolor="#333"),
                                   angularaxis=dict(gridcolor="#333"), bgcolor="rgba(0,0,0,0)"),
                        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#ccc"), height=350, margin=dict(t=30,b=30),
                    )
                    st.plotly_chart(fig, use_container_width=True)

            st.markdown("### 💬 Drafted Response")
            draft = result.get("response")
            if draft:
                st.info(draft.get("response_text", "No response generated"))
                if draft.get("citations"):
                    st.caption(f"Citations: {', '.join(draft['citations'])}")


# ── Eval Dashboard Page ───────────────────────────────────
elif page == "📊 Eval Dashboard":
    st.markdown("# 📊 Evaluation Dashboard")
    try:
        resp = requests.get(f"{API_URL}/evals/summary", timeout=10)
        summary = resp.json()
    except:
        st.warning("Cannot connect to API. Make sure the server is running.")
        st.stop()

    cols = st.columns(4)
    with cols[0]:
        metric_card(summary.get("total_processed", 0), "Tickets Processed")
    with cols[1]:
        metric_card(f"{summary.get('pass_rate', 0):.0%}", "Pass Rate")
    with cols[2]:
        avg = summary.get("avg_scores", {})
        composite = sum(avg.values()) / len(avg) if avg else 0
        metric_card(f"{composite:.3f}", "Avg Composite", "#00ccff")
    with cols[3]:
        metric_card(f"{summary.get('avg_latency_ms', 0):.0f}ms", "Avg Latency", "#ffaa00")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Score Breakdown")
        avg_scores = summary.get("avg_scores", {})
        if avg_scores:
            fig = go.Figure(go.Bar(
                x=list(avg_scores.values()), y=list(avg_scores.keys()), orientation="h",
                marker=dict(color=["#00ff88","#00ccff","#ffaa00","#ff6444","#aa66ff"]),
            ))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#ccc"), xaxis=dict(range=[0,1], gridcolor="#222"),
                yaxis=dict(gridcolor="#222"), height=300, margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Category Distribution")
        cats = summary.get("category_distribution", {})
        if cats:
            fig = px.pie(values=list(cats.values()), names=list(cats.keys()),
                color_discrete_sequence=px.colors.sequential.Viridis)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#ccc"),
                height=300, margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)


# ── Trace Explorer ────────────────────────────────────────
elif page == "🔍 Trace Explorer":
    st.markdown("# 🔍 Agent Trace Explorer")
    ticket_id = st.text_input("Enter Ticket ID")
    if ticket_id:
        try:
            resp = requests.get(f"{API_URL}/tickets/{ticket_id}/trace", timeout=10)
            if resp.status_code == 404:
                st.warning("Ticket not found")
            else:
                trace = resp.json()
                for section in ["ticket", "triage", "retrieval", "draft", "evaluation", "latency_ms"]:
                    with st.expander(f"📋 {section.title()}", expanded=section in ("triage","evaluation")):
                        st.json(trace.get(section, {}))
        except Exception as e:
            st.error(f"Error: {e}")


# ── Health Page ───────────────────────────────────────────
elif page == "❤️ Health":
    st.markdown("# ❤️ System Health")
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        health = resp.json()
        st.success(f"Status: {health.get('status', 'unknown')}")
        cols = st.columns(len(health.get("agents", {})))
        for col, (name, status) in zip(cols, health.get("agents", {}).items()):
            with col:
                metric_card("✓" if status == "ready" else "✗", name.title(),
                           "#00ff88" if status == "ready" else "#ff4466")
        st.info(f"Vector Store: {health.get('vector_store', 'unknown')}")
    except:
        st.error("Cannot connect to API server")
