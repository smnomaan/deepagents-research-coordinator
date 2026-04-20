"""
Tools package — custom tools available to subagents.

ABOUT TOOLS IN DEEPAGENTS
-------------------------
When you call create_deep_agent(), the agent AUTOMATICALLY gets a set of
built-in tools (write_todos, ls, read_file, write_file, edit_file, glob,
grep, task). You don't need to pass these — they're always there.

The `tools` parameter is for ADDITIONAL custom tools you want to add.
In our case, we have two custom tools:

  - query_knowledge_base: Given to the research-specialist subagent
  - verify_claim: Given to the fact-checker subagent

The coordinator agent gets ZERO custom tools. It can only use the built-in
filesystem/planning tools and delegate via task(). This forces it to actually
use its subagents, which is the whole point of the demo.
"""

from src.tools.knowledge_base import query_knowledge_base
from src.tools.fact_checker import verify_claim

__all__ = ["query_knowledge_base", "verify_claim"]
