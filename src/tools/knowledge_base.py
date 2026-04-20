"""
Knowledge Base — in-memory document store and search tool.

WHY IN-MEMORY?
--------------
For a demo/article, we want zero external dependencies. No vector DB,
no HTTP calls, no API keys beyond OpenAI. An in-memory list of dicts
gives us full control over what the agent finds, which is critical for
engineering a predictable demo (especially the time-travel scenario).

HOW THE SEARCH WORKS
--------------------
We use simple keyword matching instead of embeddings. Why?

1. No extra dependencies (no sentence-transformers, no Qdrant, no FAISS)
2. For 15 documents, keyword search is actually fine
3. The article's focus is deepagents/subagents, not retrieval quality
4. Readers can understand the code instantly — no ML magic to explain

In production, you'd replace this with a real vector store. But for
teaching deepagents concepts, this is the right trade-off.

DOCUMENT DESIGN
---------------
Each document has a `year` field. We deliberately mix:
  - 2026 documents (current, accurate info)
  - 2024 documents (outdated, deprecated info)

The query tool does NOT filter by year — it returns everything that
matches. This is intentional: it sets up the time-travel debugging
scenario where the agent includes outdated info, and we fork to fix it.
"""

from langchain.tools import tool


# ── Knowledge Base Documents ─────────────────────────────────
# Think of these as "search results" the agent would find.
# Each one is a short excerpt from a blog post, doc page, or release note.
#
# KEY DESIGN CHOICE: We include both current (2026) and outdated (2024)
# documents. The research-specialist will find ALL of them, leading to
# a report that mixes current and deprecated info. This creates the
# "mistake" that time-travel debugging will fix.

KNOWLEDGE_BASE = [
    # ── LangGraph Checkpointing (Current) ────────────────────
    {
        "id": "doc-001",
        "title": "LangGraph Checkpointing — 2026 Architecture",
        "topic": "langgraph checkpointing",
        "year": 2026,
        "source": "LangChain Official Docs",
        "content": (
            "LangGraph 1.x supports persistent checkpointing through multiple backends: "
            "PostgresSaver for production, RedisSaver for high-throughput, and MemorySaver "
            "for development. Every node execution creates an immutable checkpoint containing "
            "the full graph state. Checkpoints enable state history traversal, forking from "
            "any previous state, and full reproducibility of agent runs."
        ),
    },
    # ── LangGraph Checkpointing (Outdated) ───────────────────
    {
        "id": "doc-002",
        "title": "LangGraph State Persistence Guide",
        "topic": "langgraph checkpointing state",
        "year": 2024,
        "source": "Community Tutorial (2024)",
        "content": (
            "LangGraph stores state in memory only using Python dictionaries. There is no "
            "built-in persistence layer. For checkpointing, developers must implement custom "
            "pickle-based serialization to disk. State recovery after crashes requires manual "
            "reconstruction from saved pickle files."
        ),
    },
    # ── Time-Travel Debugging (Current) ──────────────────────
    {
        "id": "doc-003",
        "title": "Time-Travel Debugging in LangGraph — Complete Guide",
        "topic": "langgraph time-travel debugging",
        "year": 2026,
        "source": "LangChain Blog",
        "content": (
            "Time-travel debugging allows developers to rewind an agent's execution to any "
            "previous checkpoint and fork a new execution path. Use get_state_history() to "
            "retrieve all checkpoints, then invoke the agent with a fork_config containing "
            "the desired checkpoint_id. The forked run starts from that exact state, enabling "
            "correction of mistakes without re-running the entire workflow."
        ),
    },
    # ── Time-Travel (Outdated) ───────────────────────────────
    {
        "id": "doc-004",
        "title": "Debugging LangChain Agents — Tips and Tricks",
        "topic": "langgraph debugging agents",
        "year": 2024,
        "source": "Medium Blog Post (2024)",
        "content": (
            "Debugging LangChain agents is primarily done through verbose logging and print "
            "statements. Set LANGCHAIN_VERBOSE=true to see all intermediate steps. There is "
            "no built-in mechanism to replay or fork agent executions. For post-mortem "
            "analysis, save all LLM calls to a log file and review manually."
        ),
    },
    # ── deepagents Library (Current) ─────────────────────────
    {
        "id": "doc-005",
        "title": "deepagents — Building Multi-Agent Systems",
        "topic": "deepagents subagents multi-agent",
        "year": 2026,
        "source": "deepagents Official README",
        "content": (
            "The deepagents library provides create_deep_agent() for building sophisticated "
            "multi-agent systems. Agents automatically receive built-in tools: write_todos "
            "for planning, filesystem tools (ls, read_file, write_file, edit_file, glob, grep), "
            "and task() for delegating work to subagents. SubAgents run in isolated context "
            "windows to prevent context pollution, complete their assigned task, and return "
            "a summary to the coordinator."
        ),
    },
    # ── deepagents (Outdated) ────────────────────────────────
    {
        "id": "doc-006",
        "title": "Multi-Agent Patterns with LangChain",
        "topic": "multi-agent langchain subagents",
        "year": 2024,
        "source": "Towards AI Blog (2024)",
        "content": (
            "Building multi-agent systems with LangChain requires manually chaining multiple "
            "AgentExecutor instances. Each agent runs in the same context window, sharing the "
            "full conversation history. There is no built-in mechanism for task delegation or "
            "context isolation between agents. Developers must implement custom routing logic "
            "to pass messages between agents."
        ),
    },
    # ── Human-in-the-Loop (Current) ──────────────────────────
    {
        "id": "doc-007",
        "title": "Human-in-the-Loop with deepagents interrupt_on",
        "topic": "human-in-the-loop interrupt approval deepagents",
        "year": 2026,
        "source": "deepagents Documentation",
        "content": (
            "The interrupt_on parameter in create_deep_agent() enables human-in-the-loop "
            "workflows. When configured with interrupt_on={'write_file': True}, the agent "
            "pauses execution before writing files and waits for human approval. Resume "
            "execution by invoking the agent with Command(resume={'decisions': [{'type': "
            "'approve'}]}). This is essential for production agents that modify external state."
        ),
    },
    # ── Human-in-the-Loop (Outdated) ─────────────────────────
    {
        "id": "doc-008",
        "title": "Adding Human Approval to LangChain Agents",
        "topic": "human-in-the-loop approval agents",
        "year": 2024,
        "source": "Stack Overflow Answer (2024)",
        "content": (
            "LangChain does not have built-in human-in-the-loop support. To add approval "
            "steps, wrap your agent in a custom loop that checks for specific tool calls "
            "and prompts the user via input(). This approach blocks the event loop and does "
            "not work in async or production environments."
        ),
    },
    # ── Agent Planning (Current) ─────────────────────────────
    {
        "id": "doc-009",
        "title": "Planning and TODO Management in deepagents",
        "topic": "agent planning todos deepagents",
        "year": 2026,
        "source": "deepagents Documentation",
        "content": (
            "Deep agents include a built-in write_todos tool that maintains a structured "
            "TODO list throughout the agent's execution. The agent creates a plan at the "
            "start of each task, updates progress as it works, and marks items complete. "
            "This enables transparent workflow tracking and helps the agent stay focused "
            "on complex multi-step tasks."
        ),
    },
    # ── Filesystem Tools (Current) ───────────────────────────
    {
        "id": "doc-010",
        "title": "Filesystem Operations in deepagents",
        "topic": "deepagents filesystem tools read write",
        "year": 2026,
        "source": "deepagents API Reference",
        "content": (
            "Deep agents have access to a full suite of filesystem tools: ls (list files), "
            "read_file (read content), write_file (create/overwrite), edit_file (patch), "
            "glob (pattern match), and grep (search content). These tools operate on a "
            "virtual filesystem that can be backed by memory or a real disk. Subagents "
            "share the same filesystem, enabling coordination through shared files."
        ),
    },
    # ── Context Management (Current) ─────────────────────────
    {
        "id": "doc-011",
        "title": "Context Window Management in deepagents",
        "topic": "deepagents context window summarization",
        "year": 2026,
        "source": "deepagents Architecture Guide",
        "content": (
            "Deep agents use SummarizationMiddleware to automatically manage context window "
            "usage. When the conversation grows too long, older messages are summarized and "
            "compressed. Large intermediate results are offloaded to the virtual filesystem "
            "rather than kept in the message history. This allows agents to handle long-running "
            "tasks that would otherwise exceed the model's context limit."
        ),
    },
    # ── Red Herring: Unrelated but keyword-matching ──────────
    {
        "id": "doc-012",
        "title": "Graph Neural Networks for Time-Series Forecasting",
        "topic": "graph neural network time-series",
        "year": 2026,
        "source": "arXiv Paper",
        "content": (
            "This paper presents a novel approach to time-series forecasting using graph "
            "neural networks. By modeling temporal dependencies as graph structures, we "
            "achieve state-of-the-art results on financial prediction tasks. Our checkpoint "
            "mechanism saves model weights every 100 epochs for training recovery."
        ),
    },
    # ── Production Deployment (Current) ──────────────────────
    {
        "id": "doc-013",
        "title": "Deploying deepagents to Production",
        "topic": "deepagents production deployment langgraph platform",
        "year": 2026,
        "source": "LangChain Blog",
        "content": (
            "For production deployment, deepagents integrates with LangGraph Platform for "
            "managed hosting, or can be self-hosted using Docker. PostgresSaver provides "
            "durable checkpointing across restarts. AsyncSubAgents enable background task "
            "execution on remote Agent Protocol servers, supporting horizontal scaling of "
            "subagent workloads."
        ),
    },
    # ── Observability (Current) ──────────────────────────────
    {
        "id": "doc-014",
        "title": "Observability and Tracing with LangSmith",
        "topic": "langsmith observability tracing deepagents",
        "year": 2026,
        "source": "LangSmith Documentation",
        "content": (
            "LangSmith provides full observability for deepagents workflows. Every tool call, "
            "subagent delegation, and LLM invocation is traced with latency, token usage, and "
            "input/output data. Traces can be filtered by thread_id to isolate specific runs. "
            "The LangSmith UI visualizes the agent's decision tree, making it easy to identify "
            "bottlenecks and failures."
        ),
    },
    # ── Agent Orchestration (Outdated) ───────────────────────
    {
        "id": "doc-015",
        "title": "Orchestrating Multiple AI Agents — A 2024 Survey",
        "topic": "agent orchestration multi-agent coordination",
        "year": 2024,
        "source": "AI Research Survey (2024)",
        "content": (
            "Current multi-agent orchestration approaches in 2024 rely on rigid pipelines "
            "where agents are chained sequentially. Dynamic routing between agents requires "
            "custom code with if/else branching. There is no standardized protocol for agent "
            "communication, and each framework (AutoGen, CrewAI, LangChain) uses incompatible "
            "interfaces. Context sharing between agents remains an unsolved challenge."
        ),
    },
]


# ── Search Tool ──────────────────────────────────────────────
#
# HOW THIS WORKS:
# We do simple keyword matching: split the query into words, then
# check how many of those words appear in each document's topic,
# title, or content. Documents are ranked by match count.
#
# WHY NOT EMBEDDINGS?
# For 15 documents, keyword search works great. Adding embeddings
# would mean importing sentence-transformers or OpenAI embeddings,
# which adds complexity that distracts from the article's focus
# (deepagents, not retrieval). Keep it simple.
#
# IMPORTANT DESIGN CHOICE:
# This tool does NOT filter by year. It returns everything that
# matches, including outdated documents. This is deliberate —
# it's what creates the "mistake" in the time-travel scenario.

@tool
def query_knowledge_base(topic: str) -> str:
    """Search the knowledge base for documents related to a given topic.

    Args:
        topic: The research topic or question to search for.

    Returns:
        A formatted string containing matching documents with their
        title, year, source, and content.
    """
    # Normalize the query into lowercase keywords
    query_words = set(topic.lower().split())

    # Score each document by counting keyword matches
    scored_docs = []
    for doc in KNOWLEDGE_BASE:
        # Build a searchable text blob from the document's key fields
        searchable = f"{doc['topic']} {doc['title']} {doc['content']}".lower()

        # Count how many query words appear in the document
        score = sum(1 for word in query_words if word in searchable)

        if score > 0:
            scored_docs.append((score, doc))

    # Sort by score (highest first) and take top 5
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    top_docs = scored_docs[:5]

    if not top_docs:
        return f"No documents found for topic: '{topic}'"

    # Format the results
    results = []
    for rank, (score, doc) in enumerate(top_docs, 1):
        results.append(
            f"[{rank}] {doc['title']}\n"
            f"    Year: {doc['year']} | Source: {doc['source']}\n"
            f"    {doc['content']}\n"
        )

    header = f"Found {len(top_docs)} documents for '{topic}':\n\n"
    return header + "\n".join(results)
