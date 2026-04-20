"""
deepagents-research-coordinator — Main Entrypoint

A self-contained demo of the deepagents library showcasing:
  - Multi-agent coordination (research-specialist + fact-checker)
  - Human-in-the-loop approval via interrupt_on
  - LangGraph time-travel debugging via checkpoint forking

The demo uses an in-memory knowledge base (no external APIs required
beyond OpenAI). The KB contains a mix of current (2026) and outdated
(2024) documents. This sets up the time-travel scenario:

  First run:  Agent retrieves ALL documents -> report includes outdated info
  Fork:       Rewind to before research -> instruct to use only 2025+ sources
  Second run: Agent produces a corrected report with current info only

Run: .\\.venv\\Scripts\\python.exe app.py
"""

import logging

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from src.agents.coordinator import create_coordinator
from src.runner import run_agent, make_config

# ── Logging Setup ────────────────────────────────────────────
# Configure the "deepagents" logger to output to console at INFO level.
# This is the ONLY place logging is configured in the project.
#
# WHY HERE AND NOT IN EACH MODULE?
# Python's logging best practice: each module creates a logger with
# `logging.getLogger("deepagents")`, but only the ENTRYPOINT (this file)
# configures handlers and format. This way:
#   - Library code never touches handlers (it just logs)
#   - The entrypoint controls where logs go and how they look
#   - Users importing your library as a package won't get unwanted output

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",    # Clean output — just the message, no timestamps
                             # Change to "%(asctime)s %(levelname)s %(message)s"
                             # for production-style output with timestamps
)
logger = logging.getLogger("deepagents")


def main():
    # ── Setup ────────────────────────────────────────────────
    # Create the coordinator agent with its two subagents
    # (research-specialist and fact-checker) and a MemorySaver
    # checkpointer for time-travel debugging.
    agent = create_coordinator()
    config, thread_id = make_config()
    logger.info("[THREAD] %s\n", thread_id)

    # ── Main Research Run ────────────────────────────────────
    # This query triggers the full workflow:
    #   1. Coordinator plans the work (write_todos)
    #   2. Delegates research to research-specialist (task)
    #   3. Reviews research notes (read_file)
    #   4. Delegates verification to fact-checker (task)
    #   5. Reviews verification report (read_file)
    #   6. Writes the final report (write_file -> triggers interrupt)
    user_query = (
        "Research the current state of LangGraph time-travel debugging "
        "and checkpointing features, including how deepagents enables "
        "multi-agent coordination. Verify all findings for accuracy, "
        "then write a comprehensive professional report."
    )
    result = run_agent(agent, user_query, config)

    # ── Time-Travel Debugging Demo ───────────────────────────
    # This is the "wow moment" for the article. We demonstrate that
    # you can rewind to ANY previous checkpoint and fork a new execution.
    #
    # HOW IT WORKS:
    # 1. get_state_history() returns ALL checkpoints from this thread
    # 2. Each checkpoint is an immutable snapshot of the agent's state
    # 3. We pick an early checkpoint (before research happened)
    # 4. We invoke the agent FROM that checkpoint with a correction
    # 5. The agent re-runs from that point with the new instruction
    #
    # This is like git: every commit is a checkpoint, and forking is
    # like creating a new branch from a past commit.

    logger.info("\n\n" + "=" * 60)
    logger.info("[TIME-TRAVEL] Debugging Demonstration")
    logger.info("=" * 60)

    states = list(agent.get_state_history(config))
    logger.info("\n[CHECKPOINTS] Found %d checkpoints in this thread.", len(states))

    if len(states) >= 3:
        # Pick an early checkpoint — ideally before the research phase.
        # We go about 2/3 back in the history to catch a pre-research state.
        fork_index = len(states) * 2 // 3
        earlier_state = states[fork_index]
        checkpoint_id = earlier_state.config["configurable"]["checkpoint_id"]

        fork_config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
            }
        }

        logger.info("[FORK] Forking from checkpoint: %s...", checkpoint_id[:16])
        logger.info(
            "[FORK] This is checkpoint %d of %d (rewinding to before research)\n",
            fork_index + 1, len(states),
        )

        # ── The Correction ───────────────────────────────────
        # This is the key instruction that changes the agent's behavior.
        # In the first run, the research-specialist retrieved ALL documents
        # (including outdated 2024 ones). Now we tell the coordinator to
        # only use current sources.
        correction = (
            "IMPORTANT CORRECTION: Only use sources from 2025 or later. "
            "Exclude any deprecated or outdated information from before 2025. "
            "The previous research included outdated sources that may contain "
            "inaccurate information. Please re-do the research and verification "
            "with this constraint, then write a corrected report."
        )

        logger.info("[CORRECTION] Sending correction instruction:")
        logger.info('  "%s..."\n', correction[:80])

        try:
            forked_result = agent.invoke(
                {"messages": [HumanMessage(content=correction)]},
                config=fork_config,
            )

            # Handle interrupts in the forked run too
            while forked_result.get("interrupts"):
                logger.info("[PAUSE] Auto-approving interrupt in forked run...")
                forked_result = agent.invoke(
                    Command(resume={"decisions": [{"type": "approve"}]}),
                    config=fork_config,
                )

            logger.info("[DONE] Forked run completed.")
            logger.info("\n[CORRECTED OUTPUT]:\n")
            forked_content = forked_result["messages"][-1].content
            # Handle content blocks format (same as runner.py)
            if isinstance(forked_content, list):
                text_parts = [
                    block["text"] for block in forked_content
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                forked_content = "\n".join(text_parts) if text_parts else str(forked_content)
            if len(forked_content) > 1000:
                logger.info(forked_content[:1000] + "\n\n... [truncated]")
            else:
                logger.info(forked_content)

        except Exception as e:
            logger.error("Forked run failed: %s", e)
            raise

        # ── Comparison ───────────────────────────────────────
        logger.info("\n" + "=" * 60)
        logger.info("[COMPARISON] Original vs Corrected")
        logger.info("=" * 60)
        logger.info("\n  Original run: May include info from 2024 (outdated) sources")
        logger.info("  Corrected run: Uses only 2025+ sources (current info)")
        logger.info("\n  This demonstrates how time-travel debugging lets you")
        logger.info("  fix agent mistakes without re-running the entire workflow.")

    else:
        logger.warning("Not enough checkpoints for a meaningful fork demo.")
        logger.warning("  Found %d checkpoints (need at least 3).", len(states))

    # ── Done ─────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("[COMPLETE] Demo finished successfully.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()