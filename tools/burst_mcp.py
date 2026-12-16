#!/usr/bin/env python3
"""Local MCP (stdio) server that exposes the NYU Burst OOD CLI as tools.

The Claude desktop app starts this on your own machine, so it uses your VPN
and the session you imported into the CLI. Standard library only (Python 3.9+).

It wraps burst_cli.py from
https://github.com/caigun/NYU-burst-OOD-connect-for-agents and passes every
argument as a list (no local shell). Login is deliberately NOT exposed: you
import your session yourself with `./burst --profile rl auth-web`.

Environment:
  BURST_PROJECT_DIR  checkout of the CLI           (default ~/burst-ood)
  BURST_PROFILE      profile name in profiles.json (default rl)
  BURST_LOCAL_DIR    only files under this folder may be uploaded or
                     downloaded                    (default ~/bach-gpt-rl)
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("BURST_PROJECT_DIR", "~/burst-ood")).expanduser().resolve()
PROFILE = os.environ.get("BURST_PROFILE", "rl")
LOCAL = Path(os.environ.get("BURST_LOCAL_DIR", "~/bach-gpt-rl")).expanduser().resolve()
PYTHON = ROOT / ".venv" / "bin" / "python"
MAX_OUT = 60000
NOISE = ("NotOpenSSLWarning", "warnings.warn(")


class ToolError(Exception):
    pass


def clip(text):
    if len(text) <= MAX_OUT:
        return text
    half = MAX_OUT // 2
    return text[:half] + "\n[... %d characters cut ...]\n" % (len(text) - MAX_OUT) + text[-half:]


def burst(args, timeout=90):
    """Run one CLI command. Returns (text, failed)."""
    if not PYTHON.is_file() or not (ROOT / "burst_cli.py").is_file():
        raise ToolError("CLI not found at %s (set BURST_PROJECT_DIR, create its .venv)" % ROOT)
    cmd = [str(PYTHON), str(ROOT / "burst_cli.py"), "--profile", PROFILE] + list(args)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=str(ROOT), stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return ("Timed out after %ds locally. The remote command may still be running: "
                "check the queue before repeating anything." % timeout), True
    err = "\n".join(l for l in p.stderr.splitlines() if not any(n in l for n in NOISE)).strip()
    text = clip(p.stdout)
    if err:
        text += ("\n" if text and not text.endswith("\n") else "") + "[stderr] " + clip(err)
    if p.returncode:
        text += "\n[exit code %d]" % p.returncode
    return text or "(no output)", p.returncode != 0


def local_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = LOCAL / path
    path = path.resolve()
    if path != LOCAL and LOCAL not in path.parents:
        raise ToolError("Local path must be inside %s" % LOCAL)
    return str(path)


def job(value):
    value = str(value)
    if not re.fullmatch(r"\d+(?:_\d+)?", value):
        raise ToolError("Expected a numeric Slurm job id")
    return value


def session(value):
    value = str(value)
    if not re.fullmatch(r"[a-f0-9-]{36}", value):
        raise ToolError("Expected an OOD session UUID")
    return value


def t_exec(a):
    timeout = max(5, min(int(a.get("timeout", 60)), 900))
    return burst(["exec", str(a["script"]), "--timeout", str(timeout)], timeout + 60)


S = {"type": "string"}
TOOLS = [
    ("config", "Show which profile, account, scratch path and state file the CLI uses. No network.",
     {}, [], lambda a: burst(["config"], 30)),
    ("sessions", "List Open OnDemand interactive (Jupyter) sessions. Also the check that the imported login still works.",
     {}, [], lambda a: burst(["sessions"])),
    ("queue", "List the user's active Slurm jobs through the OOD dashboard. Works without a Jupyter session.",
     {}, [], lambda a: burst(["queue"])),
    ("attach", "Attach to a RUNNING Jupyter session so that exec/put/get/status work through it.",
     {"session_id": S}, ["session_id"], lambda a: burst(["attach", session(a["session_id"])])),
    ("launch", "Start a CPU-only Jupyter session to use as the command channel. Uses the course allocation; "
               "only when no suitable session exists.",
     {"hours": {"type": "integer", "minimum": 1, "maximum": 12}}, [],
     lambda a: burst(["launch", "--hours", str(int(a.get("hours", 1)))], 120)),
    ("stop_session", "Cancel one OOD interactive session by UUID.",
     {"session_id": S}, ["session_id"], lambda a: burst(["stop-session", session(a["session_id"])])),
    ("doctor", "Check identity, Slurm commands and scratch on the attached session.",
     {}, [], lambda a: burst(["doctor"], 120)),
    ("exec", "Run a short bash script on the attached cluster session (sbatch, squeue, sacct, tail, git pull...). "
             "Returns combined output and the remote exit code. Submit long work with sbatch instead.",
     {"script": S, "timeout": {"type": "integer", "minimum": 5, "maximum": 900}}, ["script"], t_exec),
    ("put", "Upload one small file (max 1 MiB) from the local project folder to a path under scratch.",
     {"local": S, "remote": S}, ["local", "remote"],
     lambda a: burst(["put", local_path(a["local"]), str(a["remote"])], 180)),
    ("get", "Download one small file (max 1 MiB) from scratch into the local project folder.",
     {"remote": S, "local": S}, ["remote", "local"],
     lambda a: burst(["get", str(a["remote"]), local_path(a["local"])], 180)),
    ("status", "Show squeue and sacct state for one job id.",
     {"job_id": S}, ["job_id"], lambda a: burst(["status", job(a["job_id"])])),
    ("cancel", "Cancel one of the user's batch jobs by id.",
     {"job_id": S}, ["job_id"], lambda a: burst(["cancel", job(a["job_id"])])),
]
BY_NAME = {t[0]: t for t in TOOLS}


def handle(method, params):
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "nyu-burst", "version": "0.1.0"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [{"name": n, "description": d,
                           "inputSchema": {"type": "object", "properties": props, "required": req}}
                          for n, d, props, req, _ in TOOLS]}
    if method == "tools/call":
        tool = BY_NAME.get(params.get("name"))
        if not tool:
            raise KeyError("unknown tool")
        args = params.get("arguments") or {}
        try:
            missing = [k for k in tool[3] if k not in args]
            if missing:
                raise ToolError("Missing argument: " + ", ".join(missing))
            text, failed = tool[4](args)
        except (ToolError, ValueError, OSError) as e:
            text, failed = "nyu-burst: %s" % e, True
        return {"content": [{"type": "text", "text": text}], "isError": failed}
    if method == "resources/list":
        return {"resources": []}
    if method == "prompts/list":
        return {"prompts": []}
    raise KeyError(method)


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict) or "method" not in msg or msg.get("id") is None:
            continue                      # notifications and responses need no reply
        try:
            reply = {"jsonrpc": "2.0", "id": msg["id"], "result": handle(msg["method"], msg.get("params") or {})}
        except KeyError:
            reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "Method not found"}}
        except Exception as e:            # never die on one bad request
            reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": str(e)}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
