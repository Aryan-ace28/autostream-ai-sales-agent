"""
AutoStream AI Sales Agent — Streamlit Frontend

A polished chat UI with a live sidebar showing intent classification,
lead collection progress, and capture status.
"""

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from agent.graph import GRAPH
from agent.state import AgentState

#  Page config 
st.set_page_config(
    page_title="AutoStream AI Sales Agent",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

#  Custom CSS 
st.markdown("""
<style>
    /* Global */
    .stApp {
        background: linear-gradient(135deg, #eaf4ff 0%, #f8fbff 50%, #dbeafe 100%);
        color: #111827;
    }

    [data-testid="stAppViewContainer"] {
        background: transparent;
    }

    [data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(8px);
        border-bottom: 1px solid rgba(191, 219, 254, 0.7);
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 6rem;
    }

    /* Main content text should stay dark on light background */
    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li,
    .stMarkdown span,
    .stMarkdown label {
        color: #111827 !important;
    }

    /* Header */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 1rem;
        margin-bottom: 0.5rem;
    }

    .main-header h1 {
        background: linear-gradient(135deg, #1d4ed8, #2563eb, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.25rem;
    }

    .main-header p {
        color: #334155 !important;
        font-size: 1rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #eff6ff 100%) !important;
        border-right: 1px solid #bfdbfe;
    }

    section[data-testid="stSidebar"] * {
        color: #111827 !important;
    }

    .sidebar-brand {
        text-align: center;
        padding: 1rem 0 1.5rem;
        border-bottom: 1px solid rgba(37, 99, 235, 0.12);
        margin-bottom: 1.5rem;
    }

    .sidebar-brand h2 {
        background: linear-gradient(135deg, #1d4ed8, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.5rem;
        font-weight: 800;
        margin: 0;
    }

    .sidebar-brand p {
        color: #475569 !important;
        font-size: 0.85rem;
        margin: 0.25rem 0 0;
    }

    /* Intent badge */
    .intent-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        letter-spacing: 0.3px;
    }

    .intent-grey {
        background: #e2e8f0;
        color: #334155 !important;
        border: 1px solid #cbd5e1;
    }

    .intent-blue {
        background: #dbeafe;
        color: #1d4ed8 !important;
        border: 1px solid #93c5fd;
    }

    .intent-green {
        background: #dcfce7;
        color: #15803d !important;
        border: 1px solid #86efac;
    }

    /* Lead checklist */
    .lead-field {
        padding: 0.45rem 0;
        font-size: 0.92rem;
    }

    .lead-field.collected {
        color: #15803d !important;
        font-weight: 500;
    }

    .lead-field.pending {
        color: #475569 !important;
    }

    /* Lead captured banner */
    .lead-captured-banner {
        background: linear-gradient(135deg, #ecfdf5, #d1fae5);
        border: 1px solid #86efac;
        border-radius: 14px;
        padding: 1.1rem;
        text-align: center;
        margin-top: 1.5rem;
        box-shadow: 0 8px 20px rgba(16, 185, 129, 0.08);
    }

    .lead-captured-banner .emoji {
        font-size: 2rem;
        display: block;
        margin-bottom: 0.5rem;
    }

    .lead-captured-banner .text {
        color: #15803d !important;
        font-weight: 700;
        font-size: 1.05rem;
    }

    /* Section headers */
    .sidebar-section {
        color: #1e3a8a !important;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.3px;
        margin: 1.5rem 0 0.75rem;
    }

    /* Divider */
    hr {
        border-color: #bfdbfe !important;
    }

    /* Chat messages */
    .stChatMessage {
        background: #ffffff !important;
        border: 1px solid #dbeafe !important;
        border-radius: 16px !important;
        box-shadow: 0 10px 25px rgba(37, 99, 235, 0.06);
        padding: 0.35rem 0.45rem;
        margin-bottom: 0.7rem;
    }

    .stChatMessage p,
    .stChatMessage div,
    .stChatMessage span,
    .stChatMessage li {
        color: #111827 !important;
    }

    /* Make assistant/user areas look cleaner */
    [data-testid="stChatMessageContent"] {
        color: #111827 !important;
    }

    /* Bottom input area: remove black background completely */
    .stChatFloatingInputContainer {
        background: linear-gradient(180deg, rgba(239, 246, 255, 0.96), rgba(219, 234, 254, 0.98)) !important;
        border-top: 1px solid #bfdbfe !important;
        padding-top: 0.75rem !important;
        padding-bottom: 0.9rem !important;
    }

    /* Chat input box */
    [data-testid="stChatInput"] {
        background: transparent !important;
    }

    [data-testid="stChatInput"] > div {
        background: #ffffff !important;
        border: 1px solid #93c5fd !important;
        border-radius: 16px !important;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.08);
    }

    [data-testid="stChatInput"] textarea {
        background: #ffffff !important;
        color: #111827 !important;
        caret-color: #2563eb !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #64748b !important;
    }

    [data-testid="stChatInput"] button {
        background: linear-gradient(135deg, #2563eb, #3b82f6) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
    }

    [data-testid="stChatInput"] button:hover {
        background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
    }

    /* Buttons / interactive elements */
    .stButton button {
        background: linear-gradient(135deg, #2563eb, #3b82f6) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
    }

    .stButton button:hover {
        background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
    }
</style>
""", unsafe_allow_html=True)


#  Initialize session state 
def init_state():
    """Initialize agent state and chat history on first load."""
    if "agent_state" not in st.session_state:
        st.session_state["agent_state"] = AgentState(
            messages=[],
            intent="unknown",
            lead_info={},
            lead_captured=False,
        )
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []


init_state()


#  Sidebar 
with st.sidebar:
    # Branding
    st.markdown("""
    <div class="sidebar-brand">
        <h2>🎬 AutoStream</h2>
        <p>AI-Powered Video Editing</p>
    </div>
    """, unsafe_allow_html=True)

    # Current Intent
    st.markdown('<div class="sidebar-section">Current Intent</div>', unsafe_allow_html=True)

    intent = st.session_state["agent_state"].get("intent", "unknown")
    intent_config = {
        "greeting": ("👋 Greeting", "intent-grey"),
        "product_inquiry": ("🔍 Product Inquiry", "intent-blue"),
        "high_intent": ("🔥 High Intent", "intent-green"),
        "unknown": ("⏳ Waiting", "intent-grey"),
    }
    label, css_class = intent_config.get(intent, ("⏳ Waiting", "intent-grey"))
    st.markdown(f'<span class="intent-badge {css_class}">{label}</span>', unsafe_allow_html=True)

    # Lead Info
    st.markdown('<div class="sidebar-section">Lead Information</div>', unsafe_allow_html=True)

    lead_info = st.session_state["agent_state"].get("lead_info", {})
    fields = [
        ("Name", lead_info.get("name")),
        ("Email", lead_info.get("email")),
        ("Platform", lead_info.get("platform")),
    ]
    for field_name, value in fields:
        if value:
            st.markdown(
                f'<div class="lead-field collected">✅ {field_name}: {value}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="lead-field pending">⬜ {field_name}: —</div>',
                unsafe_allow_html=True,
            )

    # Lead Captured Banner
    if st.session_state["agent_state"].get("lead_captured"):
        st.markdown("""
        <div class="lead-captured-banner">
            <span class="emoji">✅</span>
            <span class="text">Lead Captured!</span>
        </div>
        """, unsafe_allow_html=True)

    # Divider + info
    st.markdown("---")
    st.markdown(
        '<p style="color:#475569; font-size:0.78rem; text-align:center;">'
        "Powered by Gemini 2.5 Flash + LangGraph"
        "</p>",
        unsafe_allow_html=True,
    )

#  Main chat area 
st.markdown("""
<div class="main-header">
    <h1>AutoStream AI Assistant</h1>
    <p>Ask about our plans, features, or get started with a free trial!</p>
</div>
""", unsafe_allow_html=True)

# Render chat history
for msg in st.session_state["chat_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Welcome message if no history
if not st.session_state["chat_history"]:
    with st.chat_message("assistant"):
        welcome = (
            "👋 Hey there! Welcome to **AutoStream** — AI-powered video editing for creators.\n\n"
            "I can help you with:\n"
            "- 📋 **Plan details & pricing**\n"
            "- 🎥 **Features & supported platforms**\n"
            "- 🚀 **Getting started with a free trial**\n\n"
            "What would you like to know?"
        )
        st.markdown(welcome)

#  Chat input 
user_input = st.chat_input("Ask about AutoStream...")

if user_input:
    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(user_input)

    # Add to chat history
    st.session_state["chat_history"].append({"role": "user", "content": user_input})

    # Prepare agent state
    agent_state = st.session_state["agent_state"]
    agent_state["messages"] = agent_state.get("messages", []) + [HumanMessage(content=user_input)]

    # Invoke agent graph with spinner
    with st.spinner("Thinking..."):
        updated_state = GRAPH.invoke(agent_state)

    # Save updated state
    st.session_state["agent_state"] = updated_state

    # Extract latest AI message
    ai_messages = [m for m in updated_state["messages"] if isinstance(m, AIMessage)]
    if ai_messages:
        ai_content = ai_messages[-1].content
    else:
        ai_content = "I'm sorry, I couldn't process that. Could you try again?"

    # Add AI response to chat history
    st.session_state["chat_history"].append({"role": "assistant", "content": ai_content})

    # Display AI response
    with st.chat_message("assistant"):
        st.markdown(ai_content)

    # Rerun to update sidebar
    st.rerun()