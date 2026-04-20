"""
Coordinator agent — the "boss" that orchestrates subagents.

THE COORDINATOR PATTERN
-----------------------
In multi-agent systems, the coordinator is the agent that PLANS and
DELEGATES but doesn't do the actual work. Think of it like a project
manager:

  - It decides WHAT needs to be done (planning)
  - It decides WHO should do it (delegation)
  - It REVIEWS the results (quality control)
  - It ASSEMBLES the final output (synthesis)

In our setup, the coordinator has ZERO custom tools. It only has the
built-in deepagents tools:

  - write_todos: Create and manage a task plan
  - ls, read_file, write_file, edit_file: Read/write files
  - task: Delegate work to subagents (THIS IS THE KEY ONE)

This means the coordinator CANNOT search the knowledge base or verify
claims directly. It MUST delegate to:

  - research-specialist (for searching the KB)
  - fact-checker (for verifying claims)

WHY NO CUSTOM TOOLS ON THE COORDINATOR?
---------------------------------------
This is a deliberate design choice for the article. It makes the
delegation pattern crystal clear: the coordinator is useless on its
own. It needs its subagents.

In a real production system, you might give the coordinator some tools
(e.g., a notification tool to alert humans). But for teaching the
concept, zero tools = maximum clarity.

ABOUT THE SYSTEM PROMPT
------------------------
The system prompt is critical — it tells the coordinator HOW to use
its subagents. Notice we explicitly name the subagents and describe
their capabilities. The coordinator uses this to decide which subagent
to call via the task() tool.

The workflow we define (Plan → Research → Verify → Write) is just a
suggestion. The LLM may deviate from it, which is fine — that's the
nature of agentic systems. But giving it a clear workflow increases
the chance of a good demo run.
"""

from deepagents import create_deep_agent
from langgraph.checkpoint.memory import MemorySaver

from src.config import MODEL
from src.agents.subagents import research_subagent, fact_checker_subagent


# ── System Prompt ────────────────────────────────────────────
# This prompt defines the coordinator's role and workflow.
# Key elements:
#   1. Role definition ("senior research coordinator")
#   2. Available subagents and their capabilities
#   3. Suggested workflow (Plan → Research → Verify → Write)
#   4. Quality expectations (approval before finalizing)

COORDINATOR_SYSTEM_PROMPT = (
    "You are a senior research coordinator. You manage a team of specialist "
    "subagents to produce high-quality research reports.\n\n"
    "YOUR TEAM:\n"
    "  - 'research-specialist': Searches the knowledge base for information. "
    "Delegate ALL research tasks to this subagent.\n"
    "  - 'fact-checker': Verifies claims against the knowledge base. "
    "Delegate ALL verification tasks to this subagent.\n\n"
    "YOUR WORKFLOW:\n"
    "  1. PLAN: Start by creating a TODO list using write_todos.\n"
    "  2. RESEARCH: Delegate research to 'research-specialist' using task().\n"
    "  3. REVIEW: Read the research notes from /research/notes.md.\n"
    "  4. VERIFY: Delegate verification to 'fact-checker' using task().\n"
    "  5. REVIEW: Read the verification report from /research/verification.md.\n"
    "  6. WRITE: Write the final report to /reports/final_report.md.\n"
    "  7. DELIVER: Respond with a summary of the report.\n\n"
    "IMPORTANT RULES:\n"
    "  - You CANNOT search the knowledge base directly — delegate to research-specialist.\n"
    "  - You CANNOT verify claims directly — delegate to fact-checker.\n"
    "  - You CAN read and write files using the built-in filesystem tools.\n"
    "  - Always review subagent outputs before proceeding to the next step.\n"
    "  - Include ALL sources with years in the final report."
)


def create_coordinator(checkpointer=None):
    """Create and return the coordinator agent.

    The coordinator has:
      - Zero custom tools (only built-in deepagents tools)
      - Two subagents (research-specialist, fact-checker)
      - Human-in-the-loop interrupt on write_file

    Args:
        checkpointer: LangGraph checkpointer for state persistence.
                      Defaults to MemorySaver() if not provided.

    Returns:
        A compiled LangGraph agent ready to be invoked.
    """
    if checkpointer is None:
        checkpointer = MemorySaver()

    return create_deep_agent(
        model=MODEL,
        # No custom tools! The coordinator can only delegate via task()
        # and use the built-in filesystem tools.
        tools=[],
        system_prompt=COORDINATOR_SYSTEM_PROMPT,
        subagents=[research_subagent, fact_checker_subagent],
        interrupt_on={
            # Pause before writing files — the human can approve or reject.
            # For the demo, we auto-approve, but this shows the concept.
            "write_file": True,
        },
        checkpointer=checkpointer,
    )
