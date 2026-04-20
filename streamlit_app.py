"""
Streamlit Dashboard for DeepAgents Research Coordinator

HOW STREAMLIT WORKS (quick primer)
-----------------------------------
Streamlit re-runs your ENTIRE script from top to bottom every time:
  - A button is clicked
  - An input changes
  - The page loads

This means you can't store state in regular Python variables — they'd
reset on every re-run. Instead, you use `st.session_state` which persists
across re-runs (it's like a dict that survives page refreshes).

KEY STREAMLIT CONCEPTS USED HERE:
  - st.set_page_config()  → Must be the FIRST Streamlit call
  - st.session_state      → Persistent state across re-runs
  - st.sidebar            → Left panel (our KB browser)
  - st.tabs               → Tabbed layout in the main area
  - st.columns            → Side-by-side layout
  - st.status             → Expandable progress indicator
  - st.expander           → Collapsible sections
  - st.code / st.markdown → Formatted display
  - st.spinner            → Loading indicator

Run with: .\.venv\Scripts\streamlit.exe run streamlit_app.py
"""

import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from src.agents.coordinator import create_coordinator
from src.runner import make_config
from src.tools.knowledge_base import KNOWLEDGE_BASE


# ─────────────────────────────────────────────────────────────
# PAGE CONFIG — Must be the very first Streamlit call!
#
# WHY: Streamlit uses this to set the browser tab title, favicon,
# and layout mode BEFORE rendering anything. If you call any other
# st.* function before this, you'll get a warning.
# ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="DeepAgents Research Coordinator",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────
# CUSTOM CSS — Making it look professional
#
# WHY: Streamlit's default styling is functional but bland.
# We inject custom CSS to make it article-screenshot-worthy.
# This CSS is injected via st.markdown with unsafe_allow_html=True.
# ─────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Main background and font */
    .stApp {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }

    /* Knowledge base document cards */
    .kb-card {
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 8px;
        border-left: 4px solid;
    }
    .kb-card-current {
        background-color: #0e1a0e;
        border-left-color: #22c55e;
    }
    .kb-card-outdated {
        background-color: #1a0e0e;
        border-left-color: #ef4444;
    }
    .kb-card h4 {
        margin: 0 0 4px 0;
        font-size: 14px;
    }
    .kb-card p {
        margin: 0;
        font-size: 12px;
        color: #9ca3af;
    }

    /* Status badges */
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 11px;
        font-weight: 600;
    }
    .badge-current {
        background-color: #166534;
        color: #bbf7d0;
    }
    .badge-outdated {
        background-color: #7f1d1d;
        color: #fecaca;
    }

    /* Execution log styling */
    .log-entry {
        padding: 8px 12px;
        border-radius: 6px;
        margin-bottom: 6px;
        font-family: 'Cascadia Code', 'Consolas', monospace;
        font-size: 13px;
    }
    .log-delegation {
        background-color: #1e1b4b;
        border-left: 3px solid #818cf8;
    }
    .log-tool {
        background-color: #1a1a2e;
        border-left: 3px solid #60a5fa;
    }
    .log-result {
        background-color: #0a1a0a;
        border-left: 3px solid #4ade80;
    }

    /* Comparison cards */
    .comparison-card {
        padding: 16px;
        border-radius: 10px;
        height: 100%;
    }
    .comparison-original {
        background-color: #1c1917;
        border: 1px solid #78716c;
    }
    .comparison-corrected {
        background-color: #0c1a0c;
        border: 1px solid #22c55e;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Section dividers */
    .section-divider {
        border: none;
        height: 1px;
        background: linear-gradient(to right, transparent, #4b5563, transparent);
        margin: 24px 0;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SESSION STATE INITIALIZATION
#
# WHY: Streamlit re-runs the script on every interaction.
# We use session_state to persist:
#   - agent: The compiled LangGraph agent (expensive to create)
#   - config: The thread config (needed for checkpoint history)
#   - thread_id: For display purposes
#   - results: The agent's output from each run
#   - logs: Execution log entries for the UI
#   - phase: Which phase the demo is in ("idle", "running", "done")
# ─────────────────────────────────────────────────────────────

if "agent" not in st.session_state:
    st.session_state.agent = None
    st.session_state.config = None
    st.session_state.thread_id = None
    st.session_state.result = None
    st.session_state.forked_result = None
    st.session_state.logs = []
    st.session_state.checkpoints = []
    st.session_state.phase = "idle"


# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────

def extract_text_content(content):
    """Extract readable text from LLM response content.

    WHY THIS EXISTS:
    OpenAI's Responses API returns content as a list of blocks:
      [{"type": "text", "text": "..."}, {"type": "function_call", ...}]

    But sometimes it's just a plain string. This function handles both.
    """
    if isinstance(content, list):
        text_parts = [
            block["text"] for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(text_parts) if text_parts else str(content)
    return str(content)


def run_agent_with_invoke(agent, query, config):
    """Run the agent using invoke() and reconstruct the execution log.

    WHY invoke() INSTEAD OF stream():
    We originally used stream() for real-time updates, but it doesn't
    properly execute subagent task() calls in deepagents. The subagent
    delegation requires the full invoke() loop to work correctly.

    invoke() blocks until the run completes, then we reconstruct
    what happened by looking at the checkpoint state history. This gives
    us both correct behavior AND a detailed execution log.

    LESSON LEARNED:
    stream() and invoke() are NOT always interchangeable. Some agent
    features (like deepagents' task() delegation) only work correctly
    with invoke(). Always test both paths if you're switching between them.
    """
    # Run the agent with invoke() — this correctly handles subagent task() calls
    result = agent.invoke(
        {"messages": [HumanMessage(content=query)]},
        config=config,
    )

    # Handle interrupts (auto-approve for the demo)
    interrupt_count = 0
    while result.get("interrupts"):
        interrupt_count += 1
        result = agent.invoke(
            Command(resume={"decisions": [{"type": "approve"}]}),
            config=config,
        )

    # Reconstruct the execution log from checkpoint state history.
    # Each checkpoint represents a step the agent took. We extract
    # the node name and any message content from each checkpoint.
    logs = []
    states = list(agent.get_state_history(config))

    for state in reversed(states):  # oldest first
        # Each state has a list of "tasks" (next nodes to run)
        # and the current node info
        node = state.metadata.get("source", "unknown")
        step = state.metadata.get("step", 0)
        writes = state.metadata.get("writes", {})

        if node == "input":
            logs.append({
                "type": "node",
                "node": "input",
                "message": "User query received",
            })
        elif writes:
            for write_node, write_data in writes.items():
                log_entry = {
                    "type": "node",
                    "node": write_node,
                    "message": f"Node '{write_node}' executed",
                }

                # Try to extract a preview from the written messages
                if write_data and isinstance(write_data, dict):
                    msgs = write_data.get("messages", [])
                    if msgs:
                        last_msg = msgs[-1] if isinstance(msgs, list) else msgs
                        content = getattr(last_msg, "content", "")
                        text = extract_text_content(content)
                        if text and len(text) > 10:
                            log_entry["preview"] = text[:300]

                logs.append(log_entry)

    if interrupt_count > 0:
        logs.append({
            "type": "interrupt",
            "message": f"Human approval requested ({interrupt_count} time(s)) - auto-approved",
        })

    return result, logs


# ─────────────────────────────────────────────────────────────
# SIDEBAR — Knowledge Base Browser
#
# WHY IN THE SIDEBAR:
# The KB is reference material — readers want to glance at it
# while watching the agent run, but it shouldn't dominate the
# screen. The sidebar is perfect for this.
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📚 Knowledge Base")
    st.caption(f"{len(KNOWLEDGE_BASE)} documents loaded")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Count current vs outdated for stats
    current_count = sum(1 for d in KNOWLEDGE_BASE if d["year"] >= 2025)
    outdated_count = len(KNOWLEDGE_BASE) - current_count
    col1, col2 = st.columns(2)
    col1.metric("Current (2025+)", current_count, delta=None)
    col2.metric("Outdated (pre-2025)", outdated_count, delta=None)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Display each document as a collapsible card
    for doc in KNOWLEDGE_BASE:
        is_current = doc["year"] >= 2025
        icon = "🟢" if is_current else "🔴"
        badge = "Current" if is_current else "Outdated"

        with st.expander(f"{icon} {doc['title']}", expanded=False):
            badge_class = "badge-current" if is_current else "badge-outdated"
            st.markdown(
                f"<span class='badge {badge_class}'>{doc['year']} - {badge}</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"Source: {doc['source']}")
            st.write(doc["content"])


# ─────────────────────────────────────────────────────────────
# MAIN AREA — Header
# ─────────────────────────────────────────────────────────────

st.markdown("# 🔬 DeepAgents Research Coordinator")
st.markdown(
    "A multi-agent system with **research-specialist** and **fact-checker** "
    "subagents, demonstrating delegation, human-in-the-loop approval, and "
    "time-travel debugging."
)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# ARCHITECTURE DIAGRAM
#
# WHY SHOW THIS: Readers need to understand the agent structure
# before seeing it run. This diagram shows the coordinator pattern
# at a glance.
# ─────────────────────────────────────────────────────────────

with st.expander("🏗 Agent Architecture", expanded=False):
    st.markdown("""
    ```
    ┌─────────────────────────────────────────────┐
    │           COORDINATOR (main agent)           │
    │  Tools: write_todos, filesystem, task()      │
    │  Custom tools: NONE (must delegate)          │
    └──────────────┬──────────────┬────────────────┘
                   │              │
          task()   │              │  task()
                   ▼              ▼
    ┌──────────────────┐  ┌──────────────────┐
    │ research-         │  │ fact-checker      │
    │ specialist        │  │                   │
    │                   │  │ Tool:             │
    │ Tool:             │  │ verify_claim()    │
    │ query_kb()        │  │                   │
    └──────────────────┘  └──────────────────┘
           │                       │
           ▼                       ▼
    ┌──────────────────────────────────────────┐
    │         KNOWLEDGE BASE (15 docs)          │
    │   🟢 Current (2025+)  🔴 Outdated (2024) │
    └──────────────────────────────────────────┘
    ```

    **Key insight**: The coordinator has **zero custom tools**. It can only
    delegate to subagents via `task()`. This forces the multi-agent pattern.
    """)


# ─────────────────────────────────────────────────────────────
# TABS — Main interaction area
# ─────────────────────────────────────────────────────────────

tab_run, tab_timetravel = st.tabs(["🚀 Run Agent", "⏪ Time-Travel Debug"])


# ── Tab 1: Run Agent ─────────────────────────────────────────

with tab_run:
    st.markdown("### Research Query")

    query = st.text_area(
        "What should the research coordinator investigate?",
        value=(
            "Research the current state of LangGraph time-travel debugging "
            "and checkpointing features, including how deepagents enables "
            "multi-agent coordination. Verify all findings for accuracy, "
            "then write a comprehensive professional report."
        ),
        height=100,
        label_visibility="collapsed",
    )

    run_col1, run_col2 = st.columns([1, 4])
    with run_col1:
        run_button = st.button("▶ Run Agent", type="primary", use_container_width=True)
    with run_col2:
        if st.session_state.thread_id:
            st.caption(f"Thread: `{st.session_state.thread_id}`")

    # ── Execution ────────────────────────────────────────────
    if run_button:
        # Initialize the agent (only once per session)
        with st.status("Initializing agent...", expanded=True) as status:
            st.write("Creating coordinator with subagents...")
            agent = create_coordinator()
            config, thread_id = make_config()

            st.session_state.agent = agent
            st.session_state.config = config
            st.session_state.thread_id = thread_id

            st.write(f"Thread ID: `{thread_id}`")
            st.write("Running agent (this may take 30-60 seconds)...")

            status.update(label="Agent running...", state="running")

            result, logs = run_agent_with_invoke(agent, query, config)

            st.session_state.result = result
            st.session_state.logs = logs

            # Get checkpoints for time-travel tab
            states = list(agent.get_state_history(config))
            st.session_state.checkpoints = states

            st.session_state.phase = "done"
            status.update(label="Agent completed!", state="complete")

    # ── Display Results ──────────────────────────────────────
    if st.session_state.phase == "done":
        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # Execution log
        st.markdown("### 📋 Execution Log")
        for i, log in enumerate(st.session_state.logs):
            if log["type"] == "interrupt":
                st.warning(f"⏸ {log['message']}")
            else:
                icon = "🤖" if "agent" in log["node"].lower() else "⚙️"
                with st.expander(f"{icon} Step {i+1}: {log['message']}", expanded=False):
                    if "preview" in log:
                        st.text(log["preview"])

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # Final output
        st.markdown("### 📄 Agent Output")
        if st.session_state.result and "messages" in st.session_state.result:
            content = st.session_state.result["messages"][-1]
            text = extract_text_content(getattr(content, "content", ""))
            st.markdown(text)
        else:
            st.info("No output captured. The agent may not have produced a final response.")

        # Checkpoint stats
        cp_count = len(st.session_state.checkpoints)
        st.success(f"✅ Run complete — {cp_count} checkpoints saved. Go to the **Time-Travel Debug** tab to try forking!")


# ── Tab 2: Time-Travel Debugging ─────────────────────────────

with tab_timetravel:
    if st.session_state.phase != "done":
        st.info("👆 Run the agent first in the **Run Agent** tab to generate checkpoints.")
    else:
        st.markdown("### ⏪ Time-Travel Debugging")
        st.markdown(
            "The agent created **{0}** checkpoints during its run. "
            "You can fork from any checkpoint and send a correction.".format(
                len(st.session_state.checkpoints)
            )
        )

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # Checkpoint timeline
        st.markdown("#### Checkpoint Timeline")
        checkpoints = st.session_state.checkpoints

        if len(checkpoints) >= 3:
            # Let user pick which checkpoint to fork from
            fork_index = st.slider(
                "Select checkpoint to fork from",
                min_value=1,
                max_value=len(checkpoints) - 1,
                value=len(checkpoints) * 2 // 3,
                help="Slide to choose an earlier checkpoint. Lower = further back in time.",
            )

            selected_cp = checkpoints[fork_index]
            cp_id = selected_cp.config["configurable"]["checkpoint_id"]
            st.code(f"Checkpoint ID: {cp_id}", language=None)

            st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

            # Correction input
            st.markdown("#### Correction Instruction")
            correction = st.text_area(
                "What correction should the agent apply?",
                value=(
                    "IMPORTANT CORRECTION: Only use sources from 2025 or later. "
                    "Exclude any deprecated or outdated information from before 2025. "
                    "The previous research included outdated sources that may contain "
                    "inaccurate information. Please re-do the research and verification "
                    "with this constraint, then write a corrected report."
                ),
                height=120,
                label_visibility="collapsed",
            )

            fork_button = st.button("⏪ Fork & Re-run", type="primary")

            if fork_button:
                agent = st.session_state.agent
                fork_config = {
                    "configurable": {
                        "thread_id": st.session_state.thread_id,
                        "checkpoint_id": cp_id,
                    }
                }

                with st.status("Forking from checkpoint...", expanded=True) as fork_status:
                    st.write(f"Forking from checkpoint `{cp_id[:16]}...`")
                    st.write("Sending correction and re-running...")

                    try:
                        forked_result, forked_logs = run_agent_with_invoke(
                            agent, correction, fork_config
                        )

                        st.session_state.forked_result = forked_result

                        fork_status.update(label="Fork completed!", state="complete")
                    except Exception as e:
                        fork_status.update(label="Fork failed!", state="error")
                        st.error(f"Error: {e}")

            # ── Side-by-Side Comparison ──────────────────────
            if st.session_state.forked_result:
                st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
                st.markdown("### 🔄 Before vs After Comparison")

                col_original, col_corrected = st.columns(2)

                with col_original:
                    st.markdown("#### ❌ Original Run")
                    st.caption("May include outdated (2024) sources")
                    if st.session_state.result and "messages" in st.session_state.result:
                        content = st.session_state.result["messages"][-1]
                        text = extract_text_content(getattr(content, "content", ""))
                        st.markdown(text[:1500] + "..." if len(text) > 1500 else text)

                with col_corrected:
                    st.markdown("#### ✅ Corrected Run")
                    st.caption("Uses only current (2025+) sources")
                    if "messages" in st.session_state.forked_result:
                        content = st.session_state.forked_result["messages"][-1]
                        text = extract_text_content(getattr(content, "content", ""))
                        st.markdown(text[:1500] + "..." if len(text) > 1500 else text)

                st.success(
                    "**This is time-travel debugging in action!** "
                    "We rewound to a past checkpoint, applied a correction, "
                    "and the agent produced a different (better) result — "
                    "without re-running the entire workflow from scratch."
                )
        else:
            st.warning(f"Only {len(checkpoints)} checkpoints found. Need at least 3 for a meaningful fork.")
