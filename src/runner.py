"""
Runner — agent invocation logic, interrupt handling, and output formatting.

ABOUT INVOCATION IN DEEPAGENTS
------------------------------
When you call agent.invoke(), the agent runs until one of three things:

  1. It finishes naturally (returns a final message)
  2. It hits an interrupt (configured via interrupt_on)
  3. It raises an exception

When an interrupt fires (e.g., before write_file), the agent PAUSES
and returns a result with an "interrupts" key. To resume, you call
agent.invoke() again with a Command(resume=...) object.

In production, you'd show a UI to the human and let them approve/reject.
For the demo, we auto-approve to keep the script non-interactive.

ABOUT THREAD IDs
----------------
Every agent invocation needs a thread_id in the config. This is how
LangGraph tracks the conversation state and checkpoints. Think of it
like a session ID:

  - Same thread_id = continuing the same conversation
  - Different thread_id = starting a new conversation
  - thread_id + checkpoint_id = forking from a specific point (time-travel!)

We use uuid4() to generate unique thread IDs. The original plan used
uuid7 (time-ordered UUIDs from the uuid-utils package), but uuid4 works
fine and doesn't require an extra dependency.

ABOUT LOGGING
-------------
We use Python's built-in `logging` module instead of print() because:

  1. It has levels (DEBUG, INFO, WARNING, ERROR) — you can control
     verbosity without deleting code
  2. It's configurable — redirect to a file, add timestamps, etc.
  3. It's the standard for any Python project that will be shared

The default config (in this module) outputs to console at INFO level,
so it looks just like print(). But users can change the level:

  import logging
  logging.getLogger("deepagents").setLevel(logging.DEBUG)   # see everything
  logging.getLogger("deepagents").setLevel(logging.WARNING) # quiet mode
"""

import logging
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.types import Command

# ── Logger Setup ─────────────────────────────────────────────
# We create a logger named "deepagents" rather than using the root logger.
# This lets users control our logging independently of other libraries.
#
# The format is intentionally minimal (just the message) so output
# looks clean in the terminal — like print() but controllable.

logger = logging.getLogger("deepagents")


def run_agent(agent, user_query: str, config: dict):
    """Invoke the agent with a user query and handle interrupts.

    This function handles the full lifecycle:
      1. Send the user query to the agent
      2. If interrupted (e.g., write_file approval), auto-approve and resume
      3. Log the final output

    Args:
        agent: A compiled LangGraph agent (from create_coordinator).
        user_query: The user's research query.
        config: LangGraph config dict with thread_id.

    Returns:
        The final result dict from the agent.

    Raises:
        Exception: Re-raised after logging if the agent fails.
    """
    logger.info("[START] Deep Research Agent...\n")
    logger.info("[QUERY] %s\n", user_query)
    logger.info("=" * 60)

    try:
        result = agent.invoke(
            {"messages": [HumanMessage(content=user_query)]},
            config=config,
        )
    except Exception as e:
        logger.error("Agent invocation failed: %s", e)
        raise

    # ── Handle Human-in-the-Loop Interrupts ──────────────────
    # The interrupt_on={'write_file': True} config means the agent
    # pauses before writing any file. In a real app, you'd show the
    # file content to a human for review. Here, we auto-approve.
    #
    # We loop because the agent might hit multiple interrupts
    # (e.g., writing research notes, then writing the final report).

    interrupt_count = 0
    while result.get("interrupts"):
        interrupt_count += 1
        logger.info("[PAUSE #%d] Human approval requested.", interrupt_count)
        logger.info("[APPROVED] Auto-approving for demo...\n")

        try:
            result = agent.invoke(
                Command(resume={"decisions": [{"type": "approve"}]}),
                config=config,
            )
        except Exception as e:
            logger.error("Resume after interrupt failed: %s", e)
            raise

    # ── Log Final Output ─────────────────────────────────────
    logger.info("\n[DONE] Main run completed.")
    logger.info("=" * 60)
    logger.info("[OUTPUT] Final Agent Response:\n")

    final_content = result["messages"][-1].content

    # The content can be either a plain string or a list of content blocks
    # (e.g., [{"type": "text", "text": "..."}, {"type": "function_call", ...}]).
    # We extract just the text parts for clean display.
    if isinstance(final_content, list):
        text_parts = [
            block["text"] for block in final_content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        final_content = "\n".join(text_parts) if text_parts else str(final_content)

    # Truncate if very long (for clean terminal output)
    if len(final_content) > 1500:
        logger.info(final_content[:1500] + "\n\n... [truncated for display]")
    else:
        logger.info(final_content)

    return result


def make_config(thread_id: str = None) -> tuple[dict, str]:
    """Create a LangGraph config dict with a thread ID.

    Args:
        thread_id: Optional thread ID. Generated via uuid4 if not provided.

    Returns:
        A tuple of (config_dict, thread_id_string).
    """
    if thread_id is None:
        thread_id = str(uuid4())
    return {"configurable": {"thread_id": thread_id}}, thread_id
