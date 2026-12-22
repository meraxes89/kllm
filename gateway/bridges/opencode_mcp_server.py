"""Stdio MCP bridge: Antigravity CLI (Gemini Helium) -> OpenCode v2.4.1 -> kllm -> Kaggle Qwen4-35B-A3B.

All diagnostics go strictly to ``sys.stderr``. Nothing except JSON-RPC MCP messages
may ever be written to ``sys.stdout``.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

# STDIO SAFETY: route every log record to stderr before anything else runs.
logging.basicConfig(
    stream=sys.stderr,
    level=os.environ.get("KLLM_MCP_LOG_LEVEL", "INFO"),
    format="[kllm-opencode-mcp] %(levelname)s %(message)s",
)
log = logging.getLogger("kllm.opencode_mcp")

DEFAULT_GATEWAY_URL = os.environ.get("KLLM_GATEWAY_URL", "http://127.0.0.1:8080").rstrip("/")
DEFAULT_MODEL = os.environ.get("KLLM_OPENCODE_MODEL", "kllm/qwen4-35b-a3b")
DEFAULT_OPENCODE_BIN = os.environ.get("OPENCODE_BIN", "opencode")
DEFAULT_CALL_TIMEOUT_S = int(os.environ.get("KLLM_MCP_CALL_TIMEOUT_S", "1140"))  # < agy 1200s, > OpenCode 900s
DRAIN_GRACE_S = float(os.environ.get("KLLM_OPENCODE_DRAIN_S", "3.0"))

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "opencode-kaggle-worker"
SERVER_VERSION = "0.1.0"


def build_opencode_argv(
    prompt: str,
    cwd: str,
    session_id: str | None = None,
    files: list[str] | None = None,
    model: str = DEFAULT_MODEL,
    opencode_bin: str = DEFAULT_OPENCODE_BIN,
    use_json: bool = True,
) -> list[str]:
    """Build exact OpenCode v2.4.1 headless subprocess argv (working dir is set via Popen cwd=)."""
    del cwd  # OpenCode v2.4.1 `run` uses process cwd instead of a --dir flag.
    argv = [
        opencode_bin,
        "run",
        "--standalone",
        "--auto",
        "--model",
        model,
    ]
    if session_id:
        argv += ["--session", session_id]
    if files:
        for f in files:
            argv += ["-f", f]
    if use_json:
        argv += ["--format", "json"]
    argv.append(prompt)
    return argv


def parse_opencode_ndjson(raw: str) -> dict[str, Any]:
    """Parse OpenCode v2.4.1 NDJSON output into session_id, text, errors, and finished flag."""
    text_parts: list[str] = []
    errors: list[str] = []
    session_id: str | None = None
    finished = False
    parsed_any = False

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        parsed_any = True
        sid = ev.get("sessionID") or ev.get("session_id")
        if sid and not session_id:
            session_id = str(sid)
        part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
        if not session_id and (part.get("sessionID") or part.get("session_id")):
            session_id = str(part.get("sessionID") or part.get("session_id"))

        ev_type = ev.get("type")
        if ev_type == "text":
            txt = part.get("text") if part else ev.get("text")
            if txt:
                text_parts.append(str(txt))
        elif ev_type == "error":
            err = ev.get("error") or part.get("text") or ev.get("message") or json.dumps(ev)
            errors.append(str(err))
        elif ev_type == "step_finish":
            finished = True

    if not parsed_any:
        return {
            "session_id": None,
            "text": raw.strip(),
            "errors": [],
            "finished": False,
            "json": False,
        }
    return {
        "session_id": session_id,
        "text": "\n".join(text_parts).strip(),
        "errors": errors,
        "finished": finished,
        "json": True,
    }


def _latest_session_id(cwd: str, opencode_bin: str = DEFAULT_OPENCODE_BIN) -> str | None:
    """Fallback lookup for the most recent OpenCode session ID."""
    try:
        res = subprocess.run(
            [opencode_bin, "session", "list", "--max-count", "1", "--format", "json"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        data = json.loads(res.stdout)
        if isinstance(data, list) and data and isinstance(data[0], dict):
            sid = data[0].get("id") or data[0].get("sessionID")
            return str(sid) if sid else None
    except Exception as e:
        log.debug("session list fallback failed: %s", e)
    return None


def _run_with_drain_guard(
    argv: list[str],
    cwd: str,
    env: dict[str, str],
    timeout_s: int,
    drain_grace_s: float = DRAIN_GRACE_S,
) -> tuple[int, str, str, bool]:
    """Run subprocess with a post-step_finish drain timeout to guard against JSON stream hangs."""
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    out_lines: list[str] = []
    err_lines: list[str] = []
    step_done_at: list[float | None] = [None]
    timed_out = False

    def read_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            out_lines.append(line)
            if '"step_finish"' in line and step_done_at[0] is None:
                step_done_at[0] = time.monotonic()

    def read_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            err_lines.append(line)

    t_out = threading.Thread(target=read_stdout, daemon=True)
    t_err = threading.Thread(target=read_stderr, daemon=True)
    t_out.start()
    t_err.start()

    deadline = time.monotonic() + timeout_s
    while proc.poll() is None:
        now = time.monotonic()
        if now >= deadline:
            timed_out = True
            proc.kill()
            break
        if step_done_at[0] is not None and (now - step_done_at[0]) >= drain_grace_s:
            log.warning("opencode stdout still open %.1fs after step_finish; terminating", drain_grace_s)
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
            break
        time.sleep(0.1)

    t_out.join(timeout=2)
    t_err.join(timeout=2)
    rc = proc.poll() if proc.poll() is not None else -1
    return rc, "".join(out_lines), "".join(err_lines), timed_out


def _git_modified_files(cwd: str) -> list[str]:
    try:
        res = subprocess.run(
            ["git", "status", "--short"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode == 0 and res.stdout.strip():
            return [line.strip() for line in res.stdout.splitlines()[:50]]
    except Exception:
        pass
    return []


def opencode_qwen_worker(
    prompt: str,
    cwd: str,
    session_id: str | None = None,
    files: list[str] | None = None,
) -> str:
    """Execute coding, repo exploration, multi-file edits, or tests on Kaggle Qwen4-35B-A3B via OpenCode v2.4.1."""
    if not cwd or not os.path.isdir(cwd):
        return f"ERROR: cwd does not exist or is not a directory: {cwd!r}"

    env = dict(os.environ)
    env.setdefault("KLLM_API_KEY", "kllm-local")
    env.setdefault("PYTHONUNBUFFERED", "1")

    argv = build_opencode_argv(prompt=prompt, cwd=cwd, session_id=session_id, files=files)
    log.info("running opencode worker in %s (session=%s)", cwd, session_id or "new")
    try:
        rc, stdout, stderr, timed_out = _run_with_drain_guard(argv, cwd=cwd, env=env, timeout_s=DEFAULT_CALL_TIMEOUT_S)
    except FileNotFoundError:
        return f"ERROR: opencode binary not found: {DEFAULT_OPENCODE_BIN!r}"
    except Exception as e:
        return f"ERROR: failed to run opencode worker: {e}"

    parsed = parse_opencode_ndjson(stdout)
    resolved_session = parsed["session_id"] or session_id or _latest_session_id(cwd)
    modified = _git_modified_files(cwd)

    lines = [
        f"session_id: {resolved_session or 'unknown'}",
        f"exit_code: {rc}" + (" (timed_out)" if timed_out else ""),
        f"model: {DEFAULT_MODEL}",
    ]
    if modified:
        lines.append("modified_files:")
        lines.extend(f"  - {m}" for m in modified)
    if parsed["errors"]:
        lines.append("errors:")
        lines.extend(f"  - {e}" for e in parsed["errors"])
    if parsed["text"]:
        lines.append("worker_output:")
        lines.append(parsed["text"])
    elif stdout.strip() and not parsed["json"]:
        lines.append("worker_output:")
        lines.append(stdout.strip())
    if stderr.strip() and rc != 0:
        lines.append("stderr:")
        lines.append(stderr.strip()[-2000:])
    return "\n".join(lines)


def _gateway_request(path: str, method: str = "GET", timeout_s: int = 15) -> dict[str, Any]:
    url = f"{os.environ.get('KLLM_GATEWAY_URL', DEFAULT_GATEWAY_URL).rstrip('/')}{path}"
    req = urllib.request.Request(url, method=method, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def kaggle_gpu_status() -> str:
    """Query local kllm daemon for Kaggle 2xT4 GPU state (sleeping|booting|warm) and remaining idle timer."""
    try:
        data = _gateway_request("/kllm/status", method="GET")
    except urllib.error.URLError as e:
        return f"state: unreachable\nerror: could not reach kllm gateway ({e.reason})"
    except Exception as e:
        return f"state: error\nerror: {e}"
    return json.dumps(data, indent=2)


def kaggle_gpu_shutdown() -> str:
    """Call local kllm daemon to immediately stop active Kaggle GPU session(s) and save quota."""
    try:
        data = _gateway_request("/kllm/shutdown", method="POST", timeout_s=60)
    except urllib.error.URLError as e:
        return f"ok: false\nerror: could not reach kllm gateway ({e.reason})"
    except Exception as e:
        return f"ok: false\nerror: {e}"
    return json.dumps(data, indent=2)


TOOL_DEFS: list[dict[str, Any]] = [
    {
        "name": "opencode_qwen_worker",
        "description": (
            "Execute coding, repo exploration, multi-file edits, or tests on Kaggle 2xT4 "
            "Qwen4-35B-A3B via OpenCode v2.4.1 (--standalone). Returns session_id, exit_code, "
            "modified_files, and worker output."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Task instructions for the Qwen4 worker."},
                "cwd": {"type": "string", "description": "Absolute path to the target repository/directory."},
                "session_id": {"type": ["string", "null"], "description": "Optional OpenCode session ID to resume."},
                "files": {
                    "type": ["array", "null"],
                    "items": {"type": "string"},
                    "description": "Optional file paths to attach with -f.",
                },
            },
            "required": ["prompt", "cwd"],
        },
    },
    {
        "name": "kaggle_gpu_status",
        "description": "Check Kaggle 2xT4 GPU status (sleeping|booting|warm), active requests, and idle countdown.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "kaggle_gpu_shutdown",
        "description": "Immediately stop active Kaggle GPU session(s) (kllm down) to preserve weekly quota.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one MCP JSON-RPC 2.0 request (pure stdlib fallback when FastMCP isn't installed)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or msg_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOL_DEFS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if name == "opencode_qwen_worker":
                text = opencode_qwen_worker(
                    prompt=args["prompt"],
                    cwd=args["cwd"],
                    session_id=args.get("session_id"),
                    files=args.get("files"),
                )
            elif name == "kaggle_gpu_status":
                text = kaggle_gpu_status()
            elif name == "kaggle_gpu_shutdown":
                text = kaggle_gpu_shutdown()
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"content": [{"type": "text", "text": text}], "isError": False},
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"content": [{"type": "text", "text": f"ERROR: {e}"}], "isError": True},
            }
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _run_stdlib_stdio() -> None:
    log.info("starting stdio MCP server (stdlib JSON-RPC mode)")
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as e:
            log.warning("dropping malformed JSON-RPC line: %s", e)
            continue
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


def _run_fastmcp() -> bool:
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore
    except Exception:
        return False

    mcp = FastMCP(SERVER_NAME)
    mcp.tool()(opencode_qwen_worker)
    mcp.tool()(kaggle_gpu_status)
    mcp.tool()(kaggle_gpu_shutdown)
    log.info("starting stdio MCP server (FastMCP mode)")
    mcp.run(transport="stdio")
    return True


def main() -> None:
    if os.environ.get("KLLM_MCP_FORCE_STDLIB") == "1" or not _run_fastmcp():
        _run_stdlib_stdio()


if __name__ == "__main__":
    main()
