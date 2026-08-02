# Explainable RAG MCP

`explainable-rag-mcp` is a production-structured Model Context Protocol server
that exposes customer-feedback retrieval-augmented generation as one tool. It
addresses three common RAG problems: opaque retrieval, unverifiable activity
history, and dependence on a single hosted model. Every answer includes
explained sources and is recorded in a tamper-evident SHA-256 hash chain.

[![Tests](https://github.com/mutsh/explainable-rag-mcp/actions/workflows/tests.yml/badge.svg)](https://github.com/mutsh/explainable-rag-mcp/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Architecture

```mermaid
flowchart LR
    Client[MCP client] -->|stdio: retrieve_and_explain| Server[Official FastMCP server]
    Server --> Agent[RAG agent]
    Data[Feedback JSON] --> Ingest[Sentence ingestion + overlap]
    Ingest --> Embed[all-MiniLM-L6-v2 + local cache]
    Embed --> FAISS[(Persistent FAISS index)]
    Agent -->|query embedding| FAISS
    FAISS --> Explain[Scores + keywords + reasons]
    Explain --> Router{LLM_PROVIDER}
    Router -->|anthropic| Claude[Claude Sonnet 5\nHaiku 4.5 fallback]
    Router -->|ollama| Ollama[Local Ollama\nphi4-mini]
    Claude --> Agent
    Ollama --> Agent
    Agent --> Audit[(Hash-chained audit_log.jsonl)]
    Agent --> Server
```

The FAISS index uses normalized vectors and inner product, which yields cosine
similarity. Embeddings are cached by model name and SHA-256 text digest. On
restart, the server loads the FAISS index and ordered chunk metadata rather than
re-embedding the corpus.

## Requirements and installation

- Python 3.10+
- Enough disk space for PyTorch, `all-MiniLM-L6-v2`, and the FAISS index

```bash
cd explainable-rag-mcp
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env  # Windows PowerShell: Copy-Item .env.example .env
```

Dependencies are exactly pinned. The server uses the official MCP Python SDK
`FastMCP` API and writes operational logging to stderr so stdio JSON-RPC is not
corrupted.

## Anthropic provider

Set these values in `.env`:

```dotenv
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your_key_here
ANTHROPIC_MODEL=claude-sonnet-5
```

For lightweight or evaluation use, set `ANTHROPIC_USE_FALLBACK=true` to select
`claude-haiku-4-5-20251001`. Rate limits, timeouts, API status failures, and
network failures are converted to clear tool responses rather than server
crashes.

## Local Ollama provider

Install Ollama from [ollama.com/download](https://ollama.com/download), then:

```bash
ollama serve
ollama pull phi4-mini
```

In a second terminal, set `LLM_PROVIDER=ollama` in `.env`. If Ollama is not
running, the MCP tool tells the caller to run `ollama serve` instead of raising
an unhandled connection error.

Docker Compose can start the optional Ollama service and the MCP container:

```bash
docker compose --profile local up -d ollama
docker compose --profile local exec ollama ollama pull phi4-mini
docker compose run --rm -e LLM_PROVIDER=ollama app --llm-provider ollama
```

## Run the MCP server

Environment-selected provider:

```bash
python -m src.mcp_server
```

CLI override:

```bash
python -m src.mcp_server --llm-provider ollama
```

Example MCP host configuration (replace the paths with absolute paths):

```json
{
  "mcpServers": {
    "explainable-rag": {
      "command": "C:\\absolute\\path\\.venv\\Scripts\\python.exe",
      "args": ["-m", "src.mcp_server", "--llm-provider", "ollama"],
      "cwd": "C:\\absolute\\path\\explainable-rag-mcp"
    }
  }
}
```

The server exposes exactly one tool:

```text
retrieve_and_explain(query: str, k: int = 3)
```

It returns `answer`, explained `sources` (chunk ID, text, score, matched
keywords, and reason), `audit_id`, and `llm_provider_used`.

## Audit verification

Each JSONL entry contains its own `entry_hash` and the SHA-256 hash of the
previous entry. `AuditLog.verify_chain()` recomputes every payload hash and link,
returning `(False, altered_entry_index)` on the first alteration. The agent
refuses to append to an already-invalid chain.

## Tests

Tests use deterministic embeddings and provider doubles, so they do not require
model downloads or paid API calls:

```bash
pytest -q
```

The test suite is also run on Python 3.10, 3.11, and 3.12 for every push to
`main` and for every pull request.

## Evaluation

The evaluation set contains ten queries with expected chunk IDs. Run both
providers and compare precision@k, recall@k, and end-to-end latency:

```bash
python -m eval.evaluate --providers anthropic ollama -k 3
```

Provider failures are reported in the final column without aborting retrieval
evaluation. For a real comparison, configure an Anthropic key and run
`ollama serve` with `phi4-mini` already pulled.

## Results

Fill this table after running the evaluation in the target environment:

| Provider | Precision@3 | Recall@3 | Mean latency (ms) | Provider errors |
|---|---:|---:|---:|---:|
| Anthropic / Claude Sonnet 5 | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Ollama / phi4-mini | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

Retrieval metrics should be identical between providers because they share the
same embedding and FAISS path; latency and generation availability differ.

## Contributing and security

Community contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md)
and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) before opening a pull request.
Please report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## License

Released under the [MIT License](LICENSE).
