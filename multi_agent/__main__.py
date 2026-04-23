"""Entry point for ``python -m multi_agent``.

Delegates to the Typer CLI defined in ``multi_agent.cli``.
"""
from multi_agent.cli import app

if __name__ == "__main__":
    app()
