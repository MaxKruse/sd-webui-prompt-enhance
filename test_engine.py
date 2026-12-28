"""Deterministic tests for the Basalt engine path in prompt_enhancer.server.

Covers the command build, the loaded-gated /health wait, dotted-alias
model discovery, basalt.slots discovery, and the reasoning_effort pin.
Pure stdlib + a fake local HTTP server; no model or binary needed.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import request

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prompt_enhancer.client import _completion_payload  # noqa: E402
from prompt_enhancer.server import (  # noqa: E402
    _build_command,
    _discover_model_name,
    _discover_slot_count,
    _wait_for_server,
    SpawnOptions,
    normalize_engine,
)

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"  {'PASS' if ok else 'FAIL'}: {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


class _FakeBasalt(BaseHTTPRequestHandler):
    health_loaded = False
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # silence
        pass

    def _json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "service": "basalt", "loaded": type(self).health_loaded})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": "qwen4-35b-a3b", "owned_by": "basalt",
                 "status": {"value": "unloaded"}, "basalt": {"slots": 2}},
                {"id": "muse-glimmer-1.5-30b-code", "owned_by": "basalt",
                 "status": {"value": "loaded"}, "basalt": {"slots": 2}},
            ]})
        elif self.path.startswith("/slots"):
            self._json(200, [{"id": 0}, {"id": 1}])
        else:
            self._json(404, {"error": {"message": "not found"}})


def main() -> int:
    print("=== command build ===")
    cmd = _build_command("C:/Dev/basalt/bin/basalt.exe", "C:/models/Muse-Glimmer-1.5-30B.basalt", 51234, SpawnOptions(), engine="basalt")
    check("spec is undefined by default (Basalt pack drafter applies)",
          not any("spec" in token for token in cmd), repr(cmd))
    check("basalt uses `serve` subcommand", cmd[1] == "serve", repr(cmd))
    check("basalt passes --model", "--model" in cmd and "C:/models/Muse-Glimmer-1.5-30B.basalt" in cmd, repr(cmd))
    check("basalt aliases to file stem", "--alias" in cmd and "Muse-Glimmer-1.5-30B" in cmd, repr(cmd))
    check("basalt defaults --max-running 2", "--max-running" in cmd and cmd[cmd.index("--max-running") + 1] == "2", repr(cmd))
    check("basalt sets port/host", "--port" in cmd and "51234" in cmd and "--host" in cmd, repr(cmd))
    check("basalt has no llama-only flags", "--no-ui" not in cmd and "-m" not in cmd and "-c" not in cmd, repr(cmd))
    check("vision defaults to off", "--vision" in cmd and cmd[cmd.index("--vision") + 1] == "off", repr(cmd))
    cmd = _build_command("llama-server", "m.gguf", 51234, SpawnOptions(vision="dynamic"))
    check("vision ignored by llama", "--vision" not in cmd, repr(cmd))
    cmd = _build_command("basalt", "m.basalt", 51234, SpawnOptions(extra_flags="--max-running 8 --alias custom --kv int8"), engine="basalt")
    check("user --max-running/--alias win", cmd.count("--max-running") == 1 and "8" in cmd and cmd.count("--alias") == 1 and "custom" in cmd, repr(cmd))
    cmd = _build_command("basalt", "m.basalt", 51234, SpawnOptions(extra_flags="--config cfg.json"), engine="basalt")
    check("--config flag suppresses --model/--alias", "--model" not in cmd and "--alias" not in cmd, repr(cmd))
    cmd = _build_command("basalt", "m.basalt", 51234, SpawnOptions(config_path="cfg.json"), engine="basalt")
    check("config_path field suppresses --model/--alias", "--model" not in cmd and "--alias" not in cmd and "--config" in cmd, repr(cmd))
    cmd = _build_command("basalt", "m.basalt", 51234, SpawnOptions(parallel=4, kv="int8", kv_pool="full", temperature=0.8, max_context=32768), engine="basalt")
    check("basalt fields map to flags", "--max-running" in cmd and cmd[cmd.index("--max-running") + 1] == "4"
          and cmd[cmd.index("--kv") + 1] == "int8" and cmd[cmd.index("--kv-pool") + 1] == "full"
          and cmd[cmd.index("--temperature") + 1] == "0.8"
          and cmd[cmd.index("--max-context") + 1] == "32768", repr(cmd))
    cmd = _build_command("llama-server", "m.gguf", 51234, SpawnOptions(kv_pool="full"))
    check("kv_pool ignored by llama", "--kv-pool" not in cmd, repr(cmd))
    cmd = _build_command("basalt", "m.basalt", 51234, SpawnOptions(parallel=4, extra_flags="--max-running 9"), engine="basalt")
    check("extra_flags --max-running beats parallel field", cmd.count("--max-running") == 1 and cmd[cmd.index("--max-running") + 1] == "9", repr(cmd))
    cmd = _build_command("llama-server", "m.gguf", 51234, SpawnOptions())
    check("llama command unchanged", cmd[:4] == ["llama-server", "-m", "m.gguf", "--port"], repr(cmd))
    cmd = _build_command("llama-server", "m.gguf", 51234, SpawnOptions(parallel=3, ngl=99, temperature=0.7, max_context=16384))
    check("llama fields map to flags", "--parallel" in cmd and cmd[cmd.index("--parallel") + 1] == "3"
          and "-ngl" in cmd and cmd[cmd.index("-ngl") + 1] == "99"
          and cmd[cmd.index("-c") + 1] == "16384" and cmd[cmd.index("--temp") + 1] == "0.7", repr(cmd))
    cmd = _build_command("llama-server", "m.gguf", 51234, SpawnOptions(kv="int8", config_path="cfg.json"))
    check("basalt-only fields ignored by llama", "--kv" not in cmd and "--config" not in cmd, repr(cmd))
    check("normalize_engine", normalize_engine("Basalt") == "basalt" and normalize_engine("bogus") == "llama")

    print("=== payload ===")
    check("basalt payload pins reasoning_effort none",
          _completion_payload("x", "s", "u", engine="basalt").get("reasoning_effort") == "none")
    check("llama payload has no reasoning_effort",
          "reasoning_effort" not in _completion_payload("x", "s", "u"))

    print("=== discovery + health against fake basalt ===")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeBasalt)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        check("basalt model discovery keeps dotted alias verbatim",
              _discover_model_name(base, engine="basalt") == "muse-glimmer-1.5-30b-code")
        check("basalt slot discovery reads basalt.slots",
              _discover_slot_count(base, "muse-glimmer-1.5-30b-code", engine="basalt") == 2)
        _FakeBasalt.health_loaded = False
        check("require_loaded waits out loaded:false",
              not _wait_for_server(base, timeout=1.0, require_loaded=True, heartbeat_interval=60))
        _FakeBasalt.health_loaded = True
        check("require_loaded accepts loaded:true",
              _wait_for_server(base, timeout=5.0, require_loaded=True, heartbeat_interval=60))
        check("plain health wait still accepts 200",
              _wait_for_server(base, timeout=5.0, heartbeat_interval=60))
    finally:
        srv.shutdown()

    print(f"\n{len(FAILURES)} failure(s)" if FAILURES else "\nAll checks passed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
