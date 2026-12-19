"""Rich Typer CLI for ToolMesh (interactive chat, single query, demo suite, catalog stats)."""

from __future__ import annotations

import uuid

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from toolmesh.agent.graph import ToolMeshAgent, TurnResult

app = typer.Typer(help="ToolMesh: Scalable LangGraph + Hybrid Tool RAG Agent CLI")
console = Console()


def _render_turn(res: TurnResult) -> None:
    debug = res.retrieval_debug
    flat_tok = debug.get("flat_prompt_tokens", 0)
    hyd_tok = debug.get("hydrated_prompt_tokens", 0)
    reduction = ((flat_tok - hyd_tok) / flat_tok * 100.0) if flat_tok > 0 else 0.0

    domains = ", ".join(f"{d['domain']} ({d['score']})" for d in res.predicted_domains)
    console.print(
        Panel(
            res.response,
            title=f"[bold green]ToolMesh[/bold green] | {res.provider} | {res.catalog_mode}",
            subtitle=(
                f"req={res.request_id} | domains=({domains}) | "
                f"executed={res.tools_executed} | tokens={hyd_tok}/{flat_tok} (-{reduction:.1f}%)"
            ),
        )
    )


@app.command()
def ask(
    query: str = typer.Argument(..., help="Natural language request"),
    catalog: str = typer.Option("paypal_55", help="paypal_55 or enterprise_500"),
    provider: str = typer.Option("auto", help="auto | gemini | ollama | simulated"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve WRITE_FINANCIAL actions"),
    session_id: str = typer.Option("cli-default", help="Session thread ID"),
) -> None:
    """Run a single query through ToolMesh."""
    agent = ToolMeshAgent(catalog_mode=catalog, provider_override=provider, hitl_strict=not auto_approve)
    try:
        res = agent.run_turn(query, session_id=session_id)
        if res.status == "AWAITING_APPROVAL" and res.pending_hitl:
            console.print(Panel(str(res.pending_hitl), title="[bold yellow]HITL Financial Confirmation Required[/bold yellow]"))
            approved = Confirm.ask("Approve financial mutation?", default=True)
            res = agent.resume_hitl(session_id=session_id, approved=approved)
        _render_turn(res)
    finally:
        agent.close()


@app.command()
def chat(
    catalog: str = typer.Option("paypal_55", help="paypal_55 or enterprise_500"),
    provider: str = typer.Option("auto", help="auto | gemini | ollama | simulated"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Disable HITL gate"),
) -> None:
    """Start an interactive multi-turn ToolMesh chat session."""
    session_id = f"chat-{uuid.uuid4().hex[:6]}"
    agent = ToolMeshAgent(catalog_mode=catalog, provider_override=provider, hitl_strict=not auto_approve)
    console.print(
        f"[bold cyan]ToolMesh Interactive Shell[/bold cyan] | provider=[green]{agent.active_provider}[/green] | "
        f"catalog=[yellow]{catalog}[/yellow] ({len(agent.registry)} tools) | type 'exit' to quit"
    )
    try:
        while True:
            q = Prompt.ask("\n[bold blue]You[/bold blue]")
            if q.strip().lower() in ("exit", "quit", "q"):
                break
            res = agent.run_turn(q, session_id=session_id)
            if res.status == "AWAITING_APPROVAL" and res.pending_hitl:
                console.print(Panel(str(res.pending_hitl), title="[bold yellow]HITL Financial Confirmation[/bold yellow]"))
                approved = Confirm.ask("Approve this financial action?", default=True)
                res = agent.resume_hitl(session_id=session_id, approved=approved)
            _render_turn(res)
    finally:
        agent.close()


@app.command()
def demo(
    catalog: str = typer.Option("enterprise_500", help="paypal_55 or enterprise_500"),
    provider: str = typer.Option("auto", help="auto | gemini | ollama | simulated"),
) -> None:
    """Execute the core assignment scenarios end-to-end."""
    session_id = f"demo-{uuid.uuid4().hex[:6]}"
    agent = ToolMeshAgent(catalog_mode=catalog, provider_override=provider, hitl_strict=False)
    queries = [
        "Send an invoice for $50 to alice@example.com",
        "What was my total sales volume last month?",
        "Is there a dispute open from user_123?",
        "What tools are available for managing invoices?",
        "What is the PayPal dispute SLA and seller protection policy?",
        "What's the status of my last request?",
    ]
    table = Table(title=f"ToolMesh End-to-End Demo ({len(agent.registry)} Tools, {agent.active_provider})")
    table.add_column("Query", style="cyan", max_width=36)
    table.add_column("Tools Executed", style="green")
    table.add_column("Tokens (Hyd/Flat)", style="magenta")
    table.add_column("Summary", max_width=50)
    try:
        for q in queries:
            res = agent.run_turn(q, session_id=session_id)
            dbg = res.retrieval_debug
            tok_str = f"{dbg.get('hydrated_prompt_tokens', 0)} / {dbg.get('flat_prompt_tokens', 0)}"
            table.add_row(q, ", ".join(res.tools_executed), tok_str, res.response[:110].replace("\n", " "))
        console.print(table)
    finally:
        agent.close()


if __name__ == "__main__":
    app()
