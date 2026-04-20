"""
Fact Checker — validates claims against the knowledge base.

WHY IS THIS A SEPARATE TOOL (AND SEPARATE SUBAGENT)?
-----------------------------------------------------
This is the key design question for the article. Why not just have
one subagent that both searches AND verifies?

The answer is about SEPARATION OF CONCERNS in multi-agent systems:

1. The research-specialist's job is to FIND information — cast a wide net,
   retrieve everything relevant, and compile notes. It shouldn't judge.

2. The fact-checker's job is to EVALUATE information — cross-reference claims,
   flag outdated sources, and assess confidence. It shouldn't search.

This mirrors real organizations: researchers gather data, reviewers verify it.
Neither role should do both, because that creates blind spots (a researcher
who also verifies their own work won't catch their own biases).

In deepagents terms, each subagent gets an ISOLATED CONTEXT WINDOW. The
fact-checker only sees the claim it's asked to verify — it doesn't carry
the full research context. This isolation prevents "confirmation bias"
where an agent that found the info is more likely to trust it.

HOW VERIFICATION WORKS
----------------------
We search the KB for documents related to the claim, then categorize them:
  - Supporting sources (content aligns with the claim)
  - Conflicting sources (content contradicts the claim)
  - Outdated sources (year < 2025 — flagged as potentially unreliable)

This is a simplified version of what a real fact-checking system does.
In production, you'd use embeddings for semantic similarity and perhaps
a dedicated fact-checking model. For the demo, keyword matching is fine.
"""

from langchain.tools import tool

# Import the knowledge base data (shared with the search tool)
from src.tools.knowledge_base import KNOWLEDGE_BASE


@tool
def verify_claim(claim: str) -> str:
    """Verify a claim by cross-referencing it against the knowledge base.

    Checks whether the claim is supported, contradicted, or based on
    outdated information. Returns a structured assessment with confidence
    level and source references.

    Args:
        claim: A specific factual claim to verify (e.g., "LangGraph supports
               persistent checkpointing via PostgresSaver").

    Returns:
        A structured verification report with confidence assessment and sources.
    """
    claim_lower = claim.lower()
    claim_words = set(claim_lower.split())

    # Find documents related to this claim
    related_docs = []
    for doc in KNOWLEDGE_BASE:
        searchable = f"{doc['topic']} {doc['title']} {doc['content']}".lower()
        score = sum(1 for word in claim_words if word in searchable)

        # Require at least 2 matching words to be considered related
        # (this avoids matching on common words like "the", "is", "a")
        if score >= 2:
            related_docs.append((score, doc))

    related_docs.sort(key=lambda x: x[0], reverse=True)

    if not related_docs:
        return (
            f"VERIFICATION RESULT for: \"{claim}\"\n"
            f"Confidence: UNVERIFIABLE\n"
            f"No related documents found in the knowledge base.\n"
            f"This claim cannot be verified with available sources."
        )

    # Categorize sources
    current_sources = []   # 2025 or later
    outdated_sources = []  # Before 2025

    for _, doc in related_docs:
        entry = f"  - [{doc['year']}] {doc['title']} ({doc['source']})"
        if doc["year"] >= 2025:
            current_sources.append(entry)
        else:
            outdated_sources.append(entry)

    # Determine confidence level based on source recency
    if current_sources and not outdated_sources:
        confidence = "HIGH"
        assessment = "Claim is supported by current sources only."
    elif current_sources and outdated_sources:
        confidence = "MEDIUM"
        assessment = (
            "Claim has mixed support. Some sources are current, but outdated "
            "sources were also found that may contain deprecated information. "
            "Recommend using only sources from 2025 or later."
        )
    elif outdated_sources and not current_sources:
        confidence = "LOW"
        assessment = (
            "WARNING: Claim is only supported by outdated sources (pre-2025). "
            "This information may be deprecated or inaccurate. Verify against "
            "current documentation before including in the report."
        )
    else:
        confidence = "UNVERIFIABLE"
        assessment = "No sources found to support or contradict this claim."

    # Build the verification report
    report = [
        f"VERIFICATION RESULT for: \"{claim}\"",
        f"Confidence: {confidence}",
        f"Assessment: {assessment}",
    ]

    if current_sources:
        report.append(f"\nCurrent Sources ({len(current_sources)}):")
        report.extend(current_sources)

    if outdated_sources:
        report.append(f"\nOutdated Sources ({len(outdated_sources)}) — USE WITH CAUTION:")
        report.extend(outdated_sources)

    return "\n".join(report)
