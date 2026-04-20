"""
Agents package — subagent definitions and coordinator factory.
"""

from src.agents.subagents import research_subagent, fact_checker_subagent
from src.agents.coordinator import create_coordinator

__all__ = ["research_subagent", "fact_checker_subagent", "create_coordinator"]
