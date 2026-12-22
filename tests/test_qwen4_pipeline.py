"""Tests for the 4-hop pipeline: Qwen4-35B-A3B config, idle watchdog, /kllm/* endpoints, and stdio MCP bridge."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from gateway import common, media, relay, scheduler
from gateway.bridges import opencode_mcp_server as bridge
from tests.kernel_loader import load_kernel, llama_argv


def test_qwen4_registry_and_kernel_tmp_storage():
    models = common.load_models()
    assert "qwen4-35b-a3b" in models
    m = models["qwen4-35b-a3b"]
    assert m["hf"] == "unsloth/Qwen4-35B-A3B-GGUF"
    assert m["quant"] == "UD-IQ4_XS"
    assert m["quant_fallback"] == "UD-Q4_K_XL"
    assert m["llamacpp_build"] == "b13605"
    assert m["ctx"] == 262144
    assert m["hf_home"] == "/tmp/hf"
    assert m["llama_cache"] == "/tmp/models"
    assert media.problems(m) == []
    assert media.kind(m) == "chat"

    args = m["args"]
    assert args[args.index("--tensor-split") + 1] == "1,1"
    assert args[args.index("-ngl") + 1] == "99"
    assert args[args.index("-ot") + 1] == "per_layer_token_embd=CPU"
    assert args[args.index("-ctk") + 1] == "q8_0"
    assert args[args.index("-ctv") + 1] == "q8_0"
    assert args[args.index("-fa") + 1] == "on"
    assert args[args.index("--parallel") + 1] == "1"

    mod = load_kernel("qwen4-35b-a3b")
    assert mod.CFG["hf_home"] == "/tmp/hf"
    assert mod.CFG["llama_cache"] == "/tmp/models"
    env = mod._llama_env()
    assert env["HF_HOME"] == "/tmp/hf"
    assert env["LLAMA_CACHE"] == "/tmp/models"

    argv = llama_argv("qwen4-35b-a3b")
    assert "--jinja" in argv
    assert "--tensor-split" in argv and argv[argv.index("--tensor-split") + 1] == "1,1"
    assert "-ot" in argv and argv[argv.index("-ot") + 1] == "per_layer_token_embd=CPU"
    assert argv[argv.index("-c") + 1] == "262144"


def test_idle_timeout_alias_and_inflight_guard(monkeypatch):
    s = scheduler.settings({"autoscale": {"idle_timeout_minutes": 12}})
    assert s["idle_stop_minutes"] == 12

    monkeypatch.setattr(relay, "cfg", lambda: {"default_model": "qwen4-35b-a3b", "autoscale": {"idle_stop_minutes": 12}})
    monkeypatch.setattr(
        relay,
        "state",
        lambda: {"backends": [{"account": "kg1", "model_key": "qwen4-35b-a3b", "started": time.time() - 3600}]},
    )
    relay.ROUTER.last_used["kaggle:kg1"] = time.time() - 900

    # Active in-flight request: NEVER count down.
    monkeypatch.setitem(relay._inflight, "n", 1)
    st_busy = relay._kllm_daemon_status()
    assert st_busy["state"] == "warm"
    assert st_busy["active_requests"] == 1
    assert st_busy["idle_seconds_remaining"] == 720

    # Idle with active_requests == 0: countdown runs.
    monkeypatch.setitem(relay._inflight, "n", 0)
    st_idle = relay._kllm_daemon_status()
    assert st_idle["state"] == "warm"
    assert st_idle["active_requests"] == 0
    assert st_idle["idle_seconds_remaining"] < 720

    # Sleeping when no backends or pending launches.
    monkeypatch.setattr(relay, "state", lambda: {"backends": [], "pending": {}})
    st_sleep = relay._kllm_daemon_status()
    assert st_sleep["state"] == "sleeping"
    assert st_sleep["idle_seconds_remaining"] == 0

    # Booting when state.json stores pending as a dict keyed by account (real format).
    monkeypatch.setattr(
        relay,
        "state",
        lambda: {"backends": [], "pending": {"kg1": {"model_key": "qwen4-35b-a3b", "status": "launching"}}},
    )
    st_boot = relay._kllm_daemon_status()
    assert st_boot["state"] == "booting"
    assert st_boot["active_model"] == "qwen4-35b-a3b"
    assert st_boot["pending_launches"] == 1
    assert st_boot["idle_seconds_remaining"] == 720


def test_opencode_argv_construction_and_ndjson_parsing():
    argv = bridge.build_opencode_argv(
        prompt="fix bug",
        cwd="/tmp/repo",
        session_id="ses_123",
        files=["a.py", "b.py"],
    )
    assert argv[:6] == ["opencode", "run", "--standalone", "--auto", "--model", "kllm/qwen4-35b-a3b"]
    assert "--dir" not in argv  # OpenCode v2.4.1 uses Popen cwd=
    assert "--session" in argv and argv[argv.index("--session") + 1] == "ses_123"
    assert argv.count("-f") == 2
    assert argv[-2:] == ["--format", "json"] or argv[-1] == "fix bug"
    assert argv[-1] == "fix bug"

    ndjson = "\n".join(
        [
            json.dumps({"type": "text", "sessionID": "ses_abc", "part": {"text": "Done!"}}),
            json.dumps({"type": "step_finish", "sessionID": "ses_abc"}),
        ]
    )
    parsed = bridge.parse_opencode_ndjson(ndjson)
    assert parsed["session_id"] == "ses_abc"
    assert parsed["text"] == "Done!"
    assert parsed["finished"] is True
    assert parsed["errors"] == []


def test_mcp_stdio_handshake_has_clean_stdout_and_three_tools():
    env = {"KLLM_MCP_FORCE_STDLIB": "1", "PYTHONUNBUFFERED": "1", "PATH": "/usr/bin:/bin"}
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "gateway" / "bridges" / "opencode_mcp_server.py")],
        input=payload,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
    )
    assert proc.returncode == 0
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 2
    init_resp = json.loads(lines[0])
    tools_resp = json.loads(lines[1])
    assert init_resp["id"] == 1
    assert init_resp["result"]["serverInfo"]["name"] == "opencode-kaggle-worker"
    names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert names == {"opencode_qwen_worker", "kaggle_gpu_status", "kaggle_gpu_shutdown"}
