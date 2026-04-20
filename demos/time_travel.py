"""
Demo: Time-travel debugging with checkpoint forking.
Covers Phase 8 from the plan.

Runs the full agent first, then demonstrates forking from an earlier checkpoint
with a corrected instruction.
"""

import logging

from langchain_core.messages import HumanMessage

from src.agents.coordinator import create_coordinator
from src.runner import run_agent, make_config

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("deepagents")


def main():
    # Create the coordinator agent
    agent = create_coordinator()

    # Generate a unique thread config
    config, thread_id = make_config()
    logger.info("Thread ID: %s\n", thread_id)

    # ── Step 1: Initial Run ──────────────────────────────────
    user_query = (
        "Research the latest LangGraph time-travel and checkpointing features in 2026 "
        "and write a short professional report."
    )
    result = run_agent(agent, user_query, config)

    # ── Step 2: Time-Travel Debugging ────────────────────────
    logger.info("\n\n[TIME-TRAVEL] Debugging Demonstration")
    logger.info("=" * 60)

    states = list(agent.get_state_history(config))
    logger.info("Found %d checkpoints in this thread.\n", len(states))

    if len(states) >= 2:
        # Pick an earlier checkpoint to fork from
        earlier_state = states[-2]
        checkpoint_id = earlier_state.config["configurable"]["checkpoint_id"]

        fork_config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
            }
        }

        logger.info("Forking from checkpoint: %s...", checkpoint_id[:12])
        logger.info("Applying correction instruction...\n")

        correction = (
            "Correction: Focus exclusively on official LangGraph and deepagents "
            "documentation from 2026. Ignore any mock or outdated information."
        )

        forked_result = agent.invoke(
            {"messages": [HumanMessage(content=correction)]},
            config=fork_config,
        )

        logger.info("Forked run completed successfully.")
        logger.info("New output preview:\n")
        forked_content = forked_result["messages"][-1].content
        if isinstance(forked_content, list):
            text_parts = [
                block["text"] for block in forked_content
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            forked_content = "\n".join(text_parts) if text_parts else str(forked_content)
        if len(forked_content) > 600:
            logger.info(forked_content[:600] + "...")
        else:
            logger.info(forked_content)
    else:
        logger.warning("Not enough checkpoints for a meaningful fork demonstration.")

    logger.info("\n" + "=" * 60)
    logger.info("Demo completed successfully. Ready for Medium article.")


if __name__ == "__main__":
    main()
