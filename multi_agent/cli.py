"""Typer CLI for MultiAgentChatSystem.

Commands
--------
``chat``         — Start an interactive multi-turn chat session.
``health``       — Check Ollama and agent readiness.
``list-products`` — List all registered product agents and their status.

The CLI bootstraps a ``ChatSystem`` using the two built-in example product
agents (OlaMoney and PhonePe) with documents from the ``products/`` directory.
Custom deployments should replace ``_build_default_system()`` with their own
product configs or import ``ChatSystem.from_product_configs()`` directly.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(
    name="multi-agent",
    help="Multi-agent chat system — route queries to product-specific RAG agents.",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)

# Project root is two levels above this file.
_PROJECT_ROOT = Path(__file__).parent.parent


def _build_default_system():
    """Construct a ChatSystem from the built-in example products."""
    from multi_agent.chat_system import ChatSystem  # noqa: PLC0415
    from multi_agent.models import ProductConfig  # noqa: PLC0415

    configs = [
        ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description=(
                "Ola Money digital wallet, cashback on Ola rides, Ola Postpaid, "
                "Ola Credit, and UPI payment services."
            ),
            document_paths=list(
                (_PROJECT_ROOT / "products" / "olamoney" / "docs").glob("*.md")
            )
            + list(
                (_PROJECT_ROOT / "products" / "olamoney" / "docs").glob("*.pdf")
            ),
            workspace_dir=_PROJECT_ROOT / "workspace" / "olamoney",
        ),
        ProductConfig(
            product_name="phonepe",
            display_name="PhonePe",
            description=(
                "PhonePe UPI payments, PhonePe wallet, bill payments, recharges, "
                "insurance, and merchant payment services."
            ),
            document_paths=list(
                (_PROJECT_ROOT / "products" / "phonepe" / "docs").glob("*.md")
            )
            + list(
                (_PROJECT_ROOT / "products" / "phonepe" / "docs").glob("*.pdf")
            ),
            workspace_dir=_PROJECT_ROOT / "workspace" / "phonepe",
        ),
    ]

    return ChatSystem.from_product_configs(configs)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command()
def chat(
    session_id: Optional[str] = typer.Option(
        None,
        "--session",
        "-s",
        help="Session ID for conversation continuity.  Auto-generated if not provided.",
    ),
    debug: bool = typer.Option(
        False,
        "--debug",
        help="Show routing decisions and agent metadata in the output.",
    ),
) -> None:
    """Start an interactive multi-turn chat session.

    Type your question at the prompt.  Press Ctrl+C or Ctrl+D to exit.
    Use ``--session`` to resume a previous conversation.
    """
    import uuid  # noqa: PLC0415

    sid = session_id or str(uuid.uuid4())[:8]

    console.print(
        Panel(
            f"[bold green]Multi-Agent Chat System[/bold green]\n"
            f"Session: [cyan]{sid}[/cyan]\n"
            "Type your question and press Enter.  Ctrl+C to exit.",
            expand=False,
        )
    )

    console.print("[dim]Initialising agents (this may take a moment on first run)...[/dim]")
    try:
        system = _build_default_system()
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"[red]Failed to initialise system: {exc}[/red]")
        raise typer.Exit(1) from exc

    console.print("[green]✓ Ready.[/green]\n")

    while True:
        try:
            query = typer.prompt("You")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not query.strip():
            continue

        with console.status("[dim]Thinking...[/dim]"):
            try:
                response = system.chat(session_id=sid, query=query)
            except Exception as exc:  # noqa: BLE001
                err_console.print(f"[red]Error: {exc}[/red]")
                continue

        console.print(f"\n[bold cyan]Assistant:[/bold cyan] {response.answer}\n")

        if debug:
            sources = ", ".join(response.sources_used) or "none"
            console.print(
                f"[dim]  Sources: {sources} | "
                f"Routing: {response.routing_rationale[:80]}[/dim]\n"
            )


@app.command()
def health() -> None:
    """Check Ollama connectivity, model availability, and agent readiness."""
    console.print("[bold]Running health check...[/bold]\n")

    try:
        system = _build_default_system()
    except Exception as exc:  # noqa: BLE001
        err_console.print(
            f"[red]Could not build system for health check: {exc}[/red]"
        )
        raise typer.Exit(1) from exc

    status = system.health_check()

    table = Table(title="System Health", show_header=True, header_style="bold magenta")
    table.add_column("Component", style="cyan")
    table.add_column("Status")

    for component, ok in status.items():
        icon = "[green]✓ OK[/green]" if ok else "[red]✗ FAIL[/red]"
        table.add_row(component, icon)

    console.print(table)

    if not all(status.values()):
        raise typer.Exit(1)


@app.command(name="list-products")
def list_products() -> None:
    """List all registered product agents and their initialisation status."""
    try:
        system = _build_default_system()
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"[red]Could not build system: {exc}[/red]")
        raise typer.Exit(1) from exc

    products = system.list_products()
    if not products:
        console.print("[yellow]No products registered.[/yellow]")
        return

    table = Table(title="Registered Products", show_header=True, header_style="bold magenta")
    table.add_column("Slug", style="cyan")
    table.add_column("Display Name")
    table.add_column("Ready")
    table.add_column("Description")

    for p in products:
        ready_icon = "[green]✓[/green]" if p["is_ready"] == "True" else "[red]✗[/red]"
        table.add_row(
            p["product_name"],
            p["display_name"],
            ready_icon,
            p["description"][:60] + ("..." if len(p["description"]) > 60 else ""),
        )

    console.print(table)
