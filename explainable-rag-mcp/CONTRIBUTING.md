# Contributing

Thank you for helping improve Explainable RAG MCP.

## Development setup

1. Fork and clone the repository.
2. Create a virtual environment with Python 3.10 or newer.
3. Install dependencies with `python -m pip install -r requirements.txt`.
4. Copy `.env.example` to `.env` and select an LLM provider.
5. Run `pytest -q` before submitting changes.

The test suite uses deterministic doubles and should not need API keys, model
downloads, or a running Ollama service.

## Pull requests

- Keep each pull request focused on one change.
- Add or update tests for behavior changes.
- Update the README when commands, configuration, or outputs change.
- Never commit credentials, generated indexes, caches, or audit logs.
- Explain the motivation, user impact, and validation performed.

By contributing, you agree that your contributions are licensed under the MIT
License.
