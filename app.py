"""
ToolBench — a LangChain multi-tool agent running on Groq, wrapped in a
custom-designed Streamlit interface.

Run locally:
    streamlit run app.py
"""

import os
import streamlit as st
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage

from tools import TOOL_REGISTRY, get_tools_by_names

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ToolBench — Agent Console",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design system — token-based CSS injection
# ---------------------------------------------------------------------------
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #0F1115;
            --panel: #171A21;
            --panel-border: #262B36;
            --text: #E4E7EC;
            --text-dim: #9AA3B2;
            --accent: #E8A33D;
            --accent-soft: rgba(232, 163, 61, 0.14);
            --tool: #6BAEDB;
            --tool-soft: rgba(107, 174, 219, 0.14);
            --good: #6FCF97;
        }

        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: var(--bg);
            color: var(--text);
        }

        section[data-testid="stSidebar"] {
            background: var(--panel);
            border-right: 1px solid var(--panel-border);
        }

        /* Header / signature block */
        .tb-header {
            display: flex;
            align-items: baseline;
            gap: 14px;
            padding: 6px 0 2px 0;
            border-bottom: 1px solid var(--panel-border);
            margin-bottom: 22px;
        }
        .tb-title {
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 700;
            font-size: 30px;
            color: var(--text);
            letter-spacing: -0.5px;
        }
        .tb-title span { color: var(--accent); }
        .tb-subtitle {
            font-family: 'JetBrains Mono', monospace;
            font-size: 13px;
            color: var(--text-dim);
        }

        /* Chat bubbles */
        .tb-msg-row { display: flex; margin: 14px 0; }
        .tb-msg-row.user { justify-content: flex-end; }
        .tb-msg-row.assistant { justify-content: flex-start; }

        .tb-bubble {
            max-width: 72%;
            padding: 12px 16px;
            border-radius: 14px;
            font-size: 15px;
            line-height: 1.5;
        }
        .tb-bubble.user {
            background: var(--accent-soft);
            border: 1px solid rgba(232, 163, 61, 0.35);
            border-bottom-right-radius: 3px;
            color: var(--text);
        }
        .tb-bubble.assistant {
            background: var(--panel);
            border: 1px solid var(--panel-border);
            border-bottom-left-radius: 3px;
            color: var(--text);
        }
        .tb-role-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--text-dim);
            margin-bottom: 4px;
        }

        /* Tool trace console */
        .tb-trace {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12.5px;
            background: #0B0D11;
            border: 1px solid var(--panel-border);
            border-left: 3px solid var(--tool);
            border-radius: 6px;
            padding: 10px 14px;
            margin: 6px 0 16px 0;
            color: var(--text-dim);
            max-width: 72%;
        }
        .tb-trace-line { margin: 3px 0; }
        .tb-trace-fn { color: var(--tool); font-weight: 700; }
        .tb-trace-arrow { color: var(--text-dim); }
        .tb-trace-result { color: var(--good); }

        /* Tool chips in sidebar */
        .tb-chip {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            background: var(--tool-soft);
            color: var(--tool);
            border: 1px solid rgba(107, 174, 219, 0.3);
            border-radius: 5px;
            padding: 2px 8px;
            margin: 2px 4px 2px 0;
        }

        .stChatInput textarea, .stTextInput input {
            background: var(--panel) !important;
            color: var(--text) !important;
            border: 1px solid var(--panel-border) !important;
        }

        div[data-testid="stExpander"] {
            background: var(--panel);
            border: 1px solid var(--panel-border);
            border-radius: 8px;
        }

        footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar — configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div style='font-family:Space Grotesk; font-weight:700; font-size:19px; "
        "color:#E4E7EC; margin-bottom:2px;'>⚙️ Console Settings</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-family:JetBrains Mono; font-size:11.5px; color:#9AA3B2; "
        "margin-bottom:16px;'>configure the agent</div>",
        unsafe_allow_html=True,
    )

    api_key_input = st.text_input(
        "GROQ_API_KEY",
        value=os.environ.get("GROQ_API_KEY", ""),
        type="password",
        help="Get a free key at console.groq.com. Falls back to GROQ_API_KEY env var / Streamlit secrets.",
    )

    model_name = st.selectbox(
        "Model",
        options=["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        index=0,
    )

    st.markdown("---")
    st.markdown(
        "<div style='font-family:JetBrains Mono; font-size:12px; color:#9AA3B2; "
        "text-transform:uppercase; letter-spacing:1px; margin-bottom:6px;'>Tools enabled</div>",
        unsafe_allow_html=True,
    )

    selected_tool_names = []
    for group_name, group_tools in TOOL_REGISTRY.items():
        with st.expander(group_name, expanded=True):
            for t in group_tools:
                checked = st.checkbox(t.name, value=True, key=f"tool_{t.name}")
                if checked:
                    selected_tool_names.append(t.name)

    st.markdown("---")
    if st.button("🗑️  Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown(
        "<div style='font-family:JetBrains Mono; font-size:10.5px; color:#4B5361; "
        "margin-top:20px;'>Built with LangChain + LangGraph + Groq</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="tb-header">
        <div class="tb-title">Tool<span>Bench</span></div>
        <div class="tb-subtitle">// multi-tool agent console — groq + langchain</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {role, content, trace}

# ---------------------------------------------------------------------------
# Render existing conversation
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    role = msg["role"]
    st.markdown(
        f"""
        <div class="tb-msg-row {role}">
            <div class="tb-bubble {role}">
                <div class="tb-role-label">{"you" if role == "user" else "toolbench"}</div>
                {msg["content"]}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if role == "assistant" and msg.get("trace"):
        trace_html = "".join(
            f"""<div class="tb-trace-line">
                    <span class="tb-trace-arrow">$</span>
                    <span class="tb-trace-fn">{step['name']}</span>({step['args']})
                    <span class="tb-trace-arrow">→</span>
                    <span class="tb-trace-result">{step['result']}</span>
                </div>"""
            for step in msg["trace"]
        )
        st.markdown(f'<div class="tb-trace">{trace_html}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Chat input + agent invocation
# ---------------------------------------------------------------------------
user_input = st.chat_input("Ask something — math, weather, time, word count, or web search...")

if user_input:
    if not api_key_input:
        st.error("Please enter your Groq API key in the sidebar (or set GROQ_API_KEY in secrets).")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_input})

    active_tools = get_tools_by_names(selected_tool_names)

    llm = ChatGroq(model=model_name, temperature=0, api_key=api_key_input)
    agent = create_react_agent(llm, tools=active_tools)

    # Build message history for the agent (simple back-and-forth, no trace needed as input)
    history = []
    for m in st.session_state.messages:
        if m["role"] == "user":
            history.append(("user", m["content"]))
        else:
            history.append(("assistant", m["content"]))

    with st.spinner("Running agent..."):
        try:
            result = agent.invoke({"messages": history})
        except Exception as e:
            st.session_state.messages.append(
                {"role": "assistant", "content": f"⚠️ Error: {e}", "trace": []}
            )
            st.rerun()

    # Parse trace: match ToolMessages back to the AIMessage tool_calls that requested them
    trace = []
    call_lookup = {}
    for m in result["messages"]:
        if isinstance(m, AIMessage) and m.tool_calls:
            for call in m.tool_calls:
                call_lookup[call["id"]] = {"name": call["name"], "args": call["args"]}
        if isinstance(m, ToolMessage):
            call_info = call_lookup.get(m.tool_call_id, {"name": "unknown", "args": {}})
            args_str = ", ".join(f'{k}="{v}"' for k, v in call_info["args"].items())
            trace.append(
                {
                    "name": call_info["name"],
                    "args": args_str,
                    "result": str(m.content)[:200],
                }
            )

    final_content = result["messages"][-1].content

    st.session_state.messages.append(
        {"role": "assistant", "content": final_content, "trace": trace}
    )
    st.rerun()
