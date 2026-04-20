"""
Demo: Basic agent run with subagent delegation.
Covers Phases 6-7 from the plan.
"""

import logging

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

    # Define the research query
    user_query = (
        "Research the latest LangGraph time-travel and checkpointing features in 2026 "
        "and write a short professional report."
    )

    # Run the agent
    result = run_agent(agent, user_query, config)

    logger.info("\n" + "=" * 60)
    logger.info("Demo completed successfully. Ready for Medium article.")


if __name__ == "__main__":
    main()
