"""
Subagent definitions — research-specialist and fact-checker.

WHAT ARE SUBAGENTS?
-------------------
In deepagents, a SubAgent is a specialized worker that the coordinator
can delegate tasks to using the built-in `task()` tool. Each subagent:

  1. Gets its OWN isolated context window (separate from the coordinator)
  2. Has its own system prompt defining its role and behavior
  3. Can have its own set of tools (different from the coordinator's)
  4. Runs to completion, then returns a SUMMARY to the coordinator

This isolation is the key insight: the subagent doesn't see the full
conversation history. It only sees the task instruction it was given.
This prevents "context pollution" — where irrelevant earlier messages
influence the subagent's behavior.

WHY THESE TWO SUBAGENTS?
-------------------------
We designed these to have GENUINELY DIFFERENT capabilities:

  - research-specialist: Has query_knowledge_base (the coordinator doesn't)
  - fact-checker: Has verify_claim (the coordinator doesn't)

The coordinator has ZERO custom tools. It can only use built-in filesystem
tools (ls, read_file, write_file) and delegate via task(). This means:

  - The coordinator CANNOT search the knowledge base directly
  - The coordinator CANNOT verify claims directly
  - It MUST delegate these tasks to the appropriate subagent

This is what makes the demo meaningful: subagents aren't just convenient,
they're NECESSARY. Without them, the coordinator is helpless.

SUBAGENT DICT FORMAT
--------------------
Each SubAgent is a TypedDict with these fields:

  Required:
    - name: str         — unique ID used when calling task()
    - description: str  — tells the coordinator WHEN to use this subagent
    - system_prompt: str — instructions for the subagent's behavior

  Optional:
    - tools: list       — custom tools (on top of built-in filesystem tools)
    - model: str        — override the coordinator's model (e.g., use a cheaper one)
    - interrupt_on: dict — human-in-the-loop for this subagent's tool calls
"""

from deepagents import SubAgent
from src.tools.knowledge_base import query_knowledge_base
from src.tools.fact_checker import verify_claim


# ── Research Specialist ──────────────────────────────────────
# This subagent's job is to FIND information. It searches the knowledge
# base, extracts relevant details, and compiles structured research notes.
#
# IMPORTANT: The system prompt does NOT tell it to filter by year.
# This is deliberate — we want it to retrieve ALL matching documents
# (including outdated ones) so the time-travel scenario has a visible
# mistake to correct.

research_subagent: SubAgent = {
    "name": "research-specialist",
    "description": (
        "Searches the knowledge base for information on a given topic. "
        "Use this subagent when you need to gather research findings. "
        "It will return comprehensive notes with all relevant sources."
    ),
    "system_prompt": (
        "You are a research specialist. Your job is to thoroughly search "
        "the knowledge base and compile comprehensive research notes.\n\n"
        "Instructions:\n"
        "1. Use the query_knowledge_base tool to search for relevant documents.\n"
        "2. Make MULTIPLE searches with different keywords to ensure broad coverage.\n"
        "3. Compile ALL findings into structured notes with clear sections.\n"
        "4. Include the source name and year for EVERY piece of information.\n"
        "5. Save your research notes using write_file to /research/notes.md.\n\n"
        "Format your notes as:\n"
        "# Research Notes: [Topic]\n"
        "## Key Findings\n"
        "- Finding 1 (Source, Year)\n"
        "- Finding 2 (Source, Year)\n"
        "## Sources Used\n"
        "- [Year] Source Name — Title"
    ),
    "tools": [query_knowledge_base],
}

# ── Fact Checker ─────────────────────────────────────────────
# This subagent's job is to EVALUATE information. It reads the research
# notes, extracts key claims, and verifies each one against the KB.
#
# The verify_claim tool will flag outdated sources, which is what makes
# the time-travel scenario's "before" state visibly problematic.

fact_checker_subagent: SubAgent = {
    "name": "fact-checker",
    "description": (
        "Verifies the accuracy of research findings by cross-referencing claims "
        "against the knowledge base. Use this subagent after research is complete "
        "to validate findings before writing the final report."
    ),
    "system_prompt": (
        "You are a fact-checker. Your job is to verify research findings for "
        "accuracy and identify any outdated or unreliable information.\n\n"
        "Instructions:\n"
        "1. Read the research notes from /research/notes.md using read_file.\n"
        "2. Extract the KEY CLAIMS from the research notes.\n"
        "3. Use the verify_claim tool to check each major claim.\n"
        "4. Pay special attention to source dates — flag anything from before 2025.\n"
        "5. Write a verification report to /research/verification.md.\n\n"
        "Format your report as:\n"
        "# Fact-Check Report\n"
        "## Verified Claims (Current Sources)\n"
        "- ✅ Claim — supported by [source]\n"
        "## Flagged Claims (Outdated Sources)\n"
        "- ⚠️ Claim — based on [year] source, may be outdated\n"
        "## Recommendation\n"
        "Summary of which findings are reliable and which should be excluded."
    ),
    "tools": [verify_claim],
}
