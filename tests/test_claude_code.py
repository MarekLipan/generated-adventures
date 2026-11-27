"""A run of Claude Code: its guardrails, resuming a conversation, and failing
with what went wrong. Claude Code itself is faked."""

import json

import pytest

from generated_adventures.core import claude_code

ROLE = claude_code.Role("adventures-gm", "http://127.0.0.1:8000/gm/mcp", "opus")


@pytest.fixture
def claude(monkeypatch, tmp_path):
    """A fake Claude Code; set its reply in ``said``, read its runs in ``runs``."""
    runs: list[dict] = []
    said = {"out": {"result": "Answered.", "num_turns": 3}, "code": 0}

    class Process:
        def __init__(self, command, cwd, **kwargs):
            config = command[command.index("--mcp-config") + 1]
            servers = json.loads(open(config, encoding="utf-8").read())
            runs.append({"command": command, "cwd": cwd, "servers": servers})
            self.returncode = said["code"]

        def communicate(self, timeout=None):
            return json.dumps(said["out"]), ""

    monkeypatch.setattr(claude_code.shutil, "which", lambda name: "claude")
    monkeypatch.setattr(claude_code.subprocess, "Popen", Process)
    monkeypatch.setattr(claude_code, "FOLDERS", tmp_path)
    return runs, said


async def test_a_run_reaches_only_its_roles_server(claude, tmp_path):
    runs, _ = claude
    said = await claude_code.run(ROLE, "Take job 1.", "c-1", resume=False)

    assert said == "Answered."
    [run] = runs
    command = run["command"]
    after = {a: command[i + 1] for i, a in enumerate(command[:-1])}
    assert after["-p"] == "Take job 1." and after["--model"] == "opus"
    assert after["--tools"] == ""  # no files, shell or web
    assert "--strict-mcp-config" in command
    assert after["--permission-mode"] == "dontAsk"
    assert after["--allowedTools"] == "mcp__adventures-gm"
    assert after["--session-id"] == "c-1"
    assert run["cwd"] == tmp_path / "adventures-gm"  # outside the project
    assert run["servers"] == {
        "mcpServers": {"adventures-gm": {"type": "http", "url": ROLE.url}}
    }
    assert not list((tmp_path / "adventures-gm").glob("*.json"))  # cleaned up


async def test_a_run_sends_its_headers_to_the_server(claude):
    runs, _ = claude
    await claude_code.run(ROLE, "Take job 5.", "c-4", False, {"x-seat": "secret"})

    server = runs[0]["servers"]["mcpServers"]["adventures-gm"]
    assert server["headers"] == {"x-seat": "secret"}


async def test_a_conversation_that_is_gone_says_so(claude, monkeypatch):
    runs, said = claude
    said["code"] = 1

    class Gone:
        def __init__(self, command, cwd, **kwargs):
            self.returncode = 1

        def communicate(self, timeout=None):
            return "", "No conversation found with session ID: c-5"

    monkeypatch.setattr(claude_code.subprocess, "Popen", Gone)
    with pytest.raises(claude_code.ConversationGone):
        await claude_code.run(ROLE, "Take job 6.", "c-5", resume=True)


async def test_a_run_resumes_a_conversation(claude):
    runs, _ = claude
    await claude_code.run(ROLE, "Take job 2.", "c-1", resume=True)

    command = runs[0]["command"]
    assert command[command.index("--resume") + 1] == "c-1"
    assert "--session-id" not in command


async def test_a_failed_run_says_why(claude):
    _, said = claude
    said["out"], said["code"] = {"is_error": True, "result": "Not signed in"}, 1

    with pytest.raises(RuntimeError, match="Not signed in"):
        await claude_code.run(ROLE, "Take job 3.", "c-2", resume=False)


async def test_without_claude_code_a_run_says_so(claude, monkeypatch):
    monkeypatch.setattr(claude_code.shutil, "which", lambda name: None)

    with pytest.raises(RuntimeError, match="isn't installed"):
        await claude_code.run(ROLE, "Take job 4.", "c-3", resume=False)
