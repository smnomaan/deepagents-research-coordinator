# 🔬 DeepAgents Research Coordinator

A multi-agent research system built with [deepagents](https://github.com/deepagents/deepagents) and [LangGraph](https://github.com/langchain-ai/langgraph), demonstrating:

- **Subagent delegation** — a coordinator with zero custom tools that must delegate all work
- **Human-in-the-loop** — interrupt-based approval before writing reports
- **Time-travel debugging** — checkpoint forking to fix agent mistakes without re-running

> 📝 **Companion article**: [How I Built a Self-Correcting Agent with Deepagents & LangGraph Time-Travel](#) *(link coming soon)*

![Streamlit Dashboard](assets/streamlit_demo.png)

---

## Architecture

```
┌──────────────────────────────────────────────┐
│           COORDINATOR (main agent)            │
│  Built-in tools: write_todos, filesystem      │
│  Custom tools: NONE (must delegate via task)   │
└──────────────┬───────────────┬────────────────┘
               │               │
      task()   │               │  task()
               ▼               ▼
┌────────────────────┐  ┌────────────────────┐
│ research-specialist │  │ fact-checker        │
│                     │  │                     │
│ Tool:               │  │ Tool:               │
│ query_knowledge_    │  │ verify_claim()      │
│ base()              │  │                     │
└─────────┬───────────┘  └──────────┬──────────┘
          │                         │
          ▼                         ▼
┌──────────────────────────────────────────────┐
│          KNOWLEDGE BASE (15 documents)        │
│    🟢 Current (2025+)   🔴 Outdated (2024)   │
└──────────────────────────────────────────────┘
```

**Key design choice**: The coordinator has **zero custom tools**. It can only delegate to its subagents via the built-in `task()` tool. This forces genuine multi-agent coordination — not just a single agent with extra tools.

---

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- An OpenAI API key

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/deepagents-research-coordinator.git
cd deepagents-research-coordinator

# Install dependencies with uv
uv sync

# Create your .env file
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### Configure Environment

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=openai:o4-mini        # or any OpenAI model
```

### Run

**CLI demo** (includes time-travel debugging):

```bash
uv run python app.py
```

**Streamlit dashboard** (interactive UI):

```bash
uv run streamlit run streamlit_app.py
```

---

## Project Structure

```
deepagents-research-coordinator/
├── app.py                          # CLI entrypoint — full demo with time-travel
├── streamlit_app.py                # Interactive Streamlit dashboard
│
├── src/
│   ├── config.py                   # Environment loading (API key, model)
│   ├── runner.py                   # Agent invocation, interrupt handling
│   │
│   ├── agents/
│   │   ├── coordinator.py          # Coordinator agent — zero custom tools
│   │   └── subagents.py            # research-specialist + fact-checker
│   │
│   └── tools/
│       ├── knowledge_base.py       # In-memory KB (15 docs) + search tool
│       └── fact_checker.py         # Claim verification tool
│
├── demos/
│   ├── basic_run.py                # Minimal agent run example
│   └── time_travel.py              # Standalone time-travel demo
│
├── .env.example                    # Template for environment variables
└── pyproject.toml                  # Dependencies (uv/pip)
```

---

## How It Works

### 1. Coordinator Pattern

The coordinator agent receives a research query and orchestrates the workflow:

```
Plan (write_todos) → Research (delegate) → Review → Verify (delegate) → Write Report
```

It **cannot** search the knowledge base or verify claims directly — it must delegate to specialized subagents using `task()`.

### 2. Subagent Delegation

Each subagent has a **unique capability** the coordinator lacks:

| Subagent | Tool | Purpose |
|----------|------|---------|
| `research-specialist` | `query_knowledge_base()` | Keyword search over 15 in-memory documents |
| `fact-checker` | `verify_claim()` | Cross-reference claims, flag outdated sources |

Subagents run in **isolated context windows** — they only see the task instruction, not the full conversation. This prevents context pollution and enables parallel execution.

### 3. Knowledge Base Design

The KB contains 15 hand-written documents mixing:
- **Current (2026)** — accurate information about LangGraph, deepagents, checkpointing
- **Outdated (2024)** — deliberately wrong/deprecated information

The search tool does **not** filter by year. This is intentional — it creates the "mistake" that time-travel debugging corrects.

### 4. Time-Travel Debugging

After the initial run, the demo:

1. Retrieves all checkpoints via `get_state_history()`
2. Forks from an early checkpoint (before research)
3. Sends a correction: *"Only use sources from 2025 or later"*
4. Re-runs from that checkpoint — producing a corrected report

```python
# Fork from a past checkpoint — like git checkout <commit>
fork_config = {
    "configurable": {
        "thread_id": thread_id,
        "checkpoint_id": checkpoint_id,  # rewind to here
    }
}
result = agent.invoke({"messages": [correction]}, config=fork_config)
```

### 5. Human-in-the-Loop

The agent pauses before writing files (`interrupt_on={"write_file": True}`). In the demo, interrupts are auto-approved. In production, you'd show the content to a human for review.

---

## Streamlit Dashboard

The interactive dashboard provides:

- **Sidebar**: Browse all 15 knowledge base documents (color-coded by year)
- **Run Agent tab**: Execute the research workflow and view results
- **Time-Travel tab**: Select a checkpoint, send a correction, and see the before/after comparison

![Dashboard Layout](assets/streamlit_layout.png)



## Configuration

| Environment Variable | Required | Default | Description |
|---------------------|----------|---------|-------------|
| `OPENAI_API_KEY` | Yes | — | Your OpenAI API key |
| `OPENAI_MODEL` | No | `openai:o4-mini` | Model to use (format: `provider:model`) |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `deepagents` | Multi-agent framework with built-in tools and subagent support |
| `langgraph` | Graph-based agent execution with checkpointing |
| `langchain-openai` | OpenAI LLM integration |
| `python-dotenv` | Load environment variables from `.env` |
| `streamlit` | Interactive web dashboard |

---

## License

MIT
