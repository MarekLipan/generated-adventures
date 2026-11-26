#!/usr/bin/env python3
"""Start a Claude Code session that plays one role at a Generated Adventures
table, and can reach nothing but that role's MCP server.

    uv run python scripts/agent.py gm      # the game master's chair
    uv run python scripts/agent.py hero    # a hero's seat: one session per hero
    uv run python scripts/agent.py hero --model haiku --url http://192.168.1.5:8000

The guardrails, so an agent learns only what its role may know:

- No built-in tools (``--tools ""``): no files, shell, web or subagents. It can't
  read the saves, logs or scenario files, which hold the plot, open the web UI,
  or add itself another server.
- Only its role's MCP server (``--strict-mcp-config``): not the desk, not your
  plugins' servers, and a hero never gets the game master's chair.
- Only that server's tools are allowed, and ``--permission-mode dontAsk``
  refuses anything else without asking you.
- It starts in its own folder outside the project
  (``~/.generated-adventures/agents/<role>``), so it loads none of the project's
  CLAUDE.md, memory or settings.

The game itself keeps a hero's seat to what the players have seen; these keep
the session around it from looking elsewhere.
"""

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

FOLDERS = Path.home() / ".generated-adventures" / "agents"


@dataclass(frozen=True)
class Role:
    server: str  # the MCP server's name, the prefix of its tools
    path: str  # where the app serves it
    model: str  # the game master writes the scenes; a hero only plays one
    prompt: str  # what the session is asked to do when it starts


ROLES = {
    "gm": Role(
        "adventures-gm",
        "/gm/mcp",
        "opus",
        "Take the game master's chair at the Generated Adventures table and keep "
        "it. Call next_job again and again; do each job and answer it. When there "
        "is no job, keep waiting: don't stop until I tell you to.",
    ),
    "hero": Role(
        "adventures-seat",
        "/seat/mcp",
        "sonnet",
        "Sit down at a Generated Adventures table and play an agent's hero. Use "
        "list_tables to find the game, and look again until it has a hero for "
        "you. If a hero is left for you to choose, choose one from the archetypes "
        "left; otherwise sit down in a free agent's seat. Then keep playing until "
        "the adventure ends: look with wait_seconds to wait for news, take your "
        "turn when the scene asks for it, and answer questions other heroes ask "
        "you. Play in character, from what your hero has seen.",
    ),
}


def command(claude: str, role: Role, url: str, model: str, folder: Path) -> list[str]:
    """The claude command line for ``role``, its MCP config written to ``folder``."""
    config = folder / "mcp.json"
    servers = {role.server: {"type": "http", "url": url.rstrip("/") + role.path}}
    config.write_text(json.dumps({"mcpServers": servers}, indent=2), encoding="utf-8")
    return [
        claude,
        role.prompt,
        "--model",
        model,
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        str(config),
        "--permission-mode",
        "dontAsk",
        "--allowedTools",
        f"mcp__{role.server}",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="A guarded Claude Code session for one role at the table."
    )
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--model", help="the Claude model (default: by role)")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="the app")
    args = parser.parse_args()

    claude = shutil.which("claude")
    if not claude:
        sys.exit("Claude Code isn't on PATH: see https://docs.claude.com/claude-code")
    role = ROLES[args.role]
    folder = FOLDERS / args.role
    folder.mkdir(parents=True, exist_ok=True)
    cmd = command(claude, role, args.url, args.model or role.model, folder)
    return subprocess.run(cmd, cwd=folder).returncode


if __name__ == "__main__":
    sys.exit(main())
