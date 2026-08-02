"""Official-SDK FastMCP stdio server exposing explainable RAG as one tool."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from typing import Any

from mcp.server.fastmcp import FastMCP

from config import Settings
from src.rag_agent import RAGAgent


logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

mcp = FastMCP(
    "explainable-rag-mcp",
    instructions=(
        "Retrieve customer feedback, generate a grounded answer, and return a "
        "human-readable explanation plus a tamper-evident audit identifier."
    ),
    json_response=True,
)

_agent: RAGAgent | None = None
_provider_override: str | None = None
_agent_lock = threading.Lock()


def _get_agent() -> RAGAgent:
    """Lazily initialize heavyweight embedding and vector-index dependencies."""
    global _agent
    if _agent is None:
        with _agent_lock:
            if _agent is None:
                _agent = RAGAgent(Settings.from_env(_provider_override))
    return _agent


@mcp.tool()
def retrieve_and_explain(query: str, k: int = 3) -> dict[str, Any]:
    """Answer from customer feedback and explain why each source was retrieved."""
    return _get_agent().retrieve_and_explain(query, k)


def main() -> None:
    """Run the MCP server over stdio with an optional provider override."""
    global _provider_override
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--llm-provider", choices=("anthropic", "ollama"), default=None
    )
    args = parser.parse_args()
    _provider_override = args.llm_provider
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
