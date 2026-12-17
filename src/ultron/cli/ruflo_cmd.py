"""``ultron ruflo``: set up and check the Ruflo agent-orchestration integration."""

from __future__ import annotations

import shutil
import subprocess

import click
from rich.console import Console
from rich.markup import escape
from rich.table import Table


def _ruflo_config():
    from ultron.core.config import load_config

    config = load_config()
    return config.tools.mcp.ruflo, config._config_dir, config.tools.mcp.enabled


@click.group()
def ruflo() -> None:
    """Ruflo multi-agent swarms as Ultron tools (needs Node.js 20+)."""


@ruflo.command()
@click.option(
    "--enable/--no-enable",
    default=True,
    help="Also turn Ruflo on in config.toml (default: on).",
)
@click.pass_context
def install(ctx: click.Context, enable: bool) -> None:
    """Install Ruflo into Ultron's home and turn it on."""
    from ultron.mcp import ruflo as ruflo_mod

    console = Console()
    cfg, config_dir, _ = _ruflo_config()
    workdir = ruflo_mod.resolve_workdir(cfg, config_dir)
    console.print(f"Installing ruflo@{cfg.version or 'latest'} into {workdir} ...")
    try:
        entry = ruflo_mod.install(cfg, config_dir)
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        console.print(f"[red]Install failed:[/red] {escape(str(exc))}")
        raise SystemExit(1)
    console.print(f"[green]Installed[/green] {entry}")
    if enable:
        from ultron.cli.config_cmd import set_config

        ctx.invoke(set_config, key="tools.mcp.ruflo.enabled", value="true")
    console.print("Check it with [cyan]ultron ruflo status[/cyan].")


@ruflo.command()
def status() -> None:
    """Show whether Ruflo is set up, and start its MCP server to check it."""
    from ultron.mcp import ruflo as ruflo_mod

    console = Console()
    cfg, config_dir, mcp_enabled = _ruflo_config()
    workdir = ruflo_mod.resolve_workdir(cfg, config_dir)
    launcher = ruflo_mod.resolve_launcher(cfg, workdir)

    table = Table(title="Ruflo", show_header=False)
    table.add_column(style="cyan")
    table.add_column()
    table.add_row("Enabled", "yes" if cfg.enabled else "no ([tools.mcp.ruflo] enabled)")
    if not mcp_enabled:
        table.add_row("MCP", "[yellow]off ([tools.mcp] enabled = false)[/yellow]")
    table.add_row("Node.js", shutil.which("node") or "[red]not found[/red]")
    table.add_row(
        "Launcher", " ".join(launcher) if launcher else "[red]not found[/red]"
    )
    table.add_row("State dir", str(workdir))
    try:
        base_url, model = ruflo_mod.provider_settings(cfg)
        ruflo_mod.provider_env(cfg)  # validates the provider name
        if cfg.provider.strip().lower() == "inherit":
            table.add_row("Agents run on", "Ruflo's own provider config")
        else:
            table.add_row("Agents run on", f"{model} at {base_url} ({cfg.provider})")
    except ValueError as exc:
        table.add_row("Agents run on", f"[red]{escape(str(exc))}[/red]")
    selected = ruflo_mod.selected_tools(cfg)
    table.add_row("Tools", f"{cfg.tools} ({len(selected) or 'all'})")
    console.print(table)

    if launcher is None:
        console.print("Run [cyan]ultron ruflo install[/cyan] (needs Node.js 20+).")
        raise SystemExit(1)
    try:
        client = ruflo_mod.open_client(cfg, config_dir)
    except Exception as exc:
        console.print(
            f"[red]Ruflo's MCP server did not start:[/red] {escape(str(exc))}"
        )
        raise SystemExit(1)
    try:
        available = {t.name for t in client.list_tools()}
    finally:
        client.close()
    exposed = [n for n in selected if n in available] if selected else sorted(available)
    missing = [n for n in selected if n not in available]
    console.print(
        f"[green]MCP server OK[/green]: {len(available)} Ruflo tools, "
        f"{len(exposed)} exposed to Ultron as {ruflo_mod.TOOL_PREFIX}*."
    )
    if missing:
        console.print(
            f"[yellow]Not in this Ruflo version:[/yellow] {', '.join(missing)}"
        )


@ruflo.command("tools")
@click.option("--all", "show_all", is_flag=True, help="List every Ruflo tool.")
def tools_cmd(show_all: bool) -> None:
    """List the Ruflo tools Ultron exposes."""
    from ultron.mcp import ruflo as ruflo_mod
    from ultron.mcp.loader import discover_server_tools

    console = Console()
    cfg, config_dir, _ = _ruflo_config()
    try:
        entry = ruflo_mod.server_entry(cfg, config_dir)
        client = ruflo_mod.open_client(cfg, config_dir)
    except Exception as exc:
        console.print(f"[red]Ruflo unavailable:[/red] {escape(str(exc))}")
        raise SystemExit(1)
    try:
        if show_all:
            entry["include_tools"] = []
        found = discover_server_tools(client, entry)
    finally:
        client.close()
    table = Table(title=f"Ruflo tools ({len(found)})")
    table.add_column("Tool", style="cyan")
    table.add_column("Description")
    for tool in sorted(found, key=lambda t: t.spec.name):
        table.add_row(tool.spec.name, tool.spec.description[:120])
    console.print(table)


@ruflo.command()
@click.argument("goal", nargs=-1, required=True)
@click.option(
    "--role",
    "roles",
    multiple=True,
    help="Agent role, in order (repeatable). Default: researcher, planner, reviewer.",
)
def team(goal: tuple[str, ...], roles: tuple[str, ...]) -> None:
    """Run GOAL through a team of Ruflo agents, as the voice assistant does."""
    from ultron.server import ruflo_team

    console = Console()
    try:
        with console.status("The Ruflo team is working on it..."):
            result = ruflo_team.team(" ".join(goal), ruflo_team._roles(list(roles)))
    except Exception as exc:
        console.print(f"[red]The Ruflo team failed:[/red] {escape(str(exc))}")
        raise SystemExit(1)
    finally:
        ruflo_team.close()
    console.print(f"[dim]Team: {', '.join(result['team'])}[/dim]")
    console.print(result["answer"])


__all__ = ["ruflo"]
