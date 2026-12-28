"""llama-server subprocess lifecycle and server introspection.

Owns everything about the *process*: building the command line, finding a
free port, spawning with continuously drained output pipes, waiting for
/health, discovering the loaded model and parallel slot count, and killing
the server.

Host-independent (stdlib only). The HTTP client for chat completions lives
in ``prompt_enhancer.client``.
"""

from __future__ import annotations

import json
import logging
import random
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, Thread
from urllib import error, request
from urllib.parse import quote

logger = logging.getLogger(__name__)

# Timeout for individual health-check and discovery polls.
_HTTP_TIMEOUT = 5

# How long to wait for the server to become healthy (model load time).
_SERVER_STARTUP_TIMEOUT = 60

# Port range to probe for a free port.
_PORT_RANGE = range(49152, 65536)

# Inference engines the extension can spawn: llama.cpp's llama-server
# (GGUF models, -m/--parallel style) and Basalt (`.basalt` packs, loaded
# via `basalt serve --model/--max-running`). Both speak the same
# OpenAI-compatible /v1/chat/completions API; only spawn, health and
# discovery differ.
ENGINE_LLAMA = "llama"
ENGINE_BASALT = "basalt"
ENGINES = (ENGINE_LLAMA, ENGINE_BASALT)


def normalize_engine(value) -> str:
    """Normalize a settings/CLI engine value; unknown values mean llama.cpp."""
    return ENGINE_BASALT if str(value or "").strip().lower() == ENGINE_BASALT else ENGINE_LLAMA


# The tiny user message used to warm up the chat endpoint. A constant so the
# offline tests (test_flow.py) register it with their fake server instead of
# hardcoding a second copy that would break silently on a change.
_WARMUP_PROMPT = "hi"


def _find_free_port() -> int:
    """Find a free TCP port by probing random ports in the ephemeral range.

    Binds a socket to confirm the port is available, then returns it.
    There's a tiny race window between releasing the socket and
    llama-server binding, but it's negligible in practice.
    """
    candidates = random.sample(_PORT_RANGE, 100)
    for port in candidates:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
                return port
        except OSError:
            continue
    # Fallback: let the OS pick
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _user_set_flag(flags_list: list[str], *names: str) -> bool:
    """Check if the user already specified any of these flags (separate or = form)."""
    for token in flags_list:
        if token in names or any(token.startswith(name + "=") for name in names):
            return True
    return False


def _user_set_ctx(flags_list: list[str]) -> bool:
    """Check if the user already specified a context size in their flags."""
    for token in flags_list:
        if token in ("-c", "--ctx-size"):
            return True
        if token.startswith("--ctx-size="):
            return True
    return False


@dataclass
class SpawnOptions:
    """Structured inference settings, one per Settings field.

    A field left at its sentinel (0 for numbers, "" for strings, -1 for
    ngl) means "unset": the engine default applies. An explicit flag in
    ``extra_flags`` always wins over the corresponding field, so power
    users can still override from the escape hatch. Engine-specific
    fields are ignored by the other engine (ngl is llama-only, kv and
    config_path are basalt-only).
    """

    parallel: int = 0        # llama --parallel / basalt --max-running; 0 = engine default
    temperature: float = 0.0  # 0 = unset
    top_p: float = 0.0        # 0 = unset
    top_k: int = 0            # 0 = unset
    min_p: float = 0.0        # 0 = unset
    max_context: int = 0      # llama -c / basalt --max-context; 0 = unset
    ngl: int = -1             # llama -ngl only; -1 = unset
    kv: str = ""              # basalt --kv only (fp16, int8, nvfp4, k8v4, k8v5)
    kv_pool: str = ""          # basalt --kv-pool only (on, full, or a token count)
    vision: str = "off"        # basalt --vision only; enhancement is text-only, never image input
    config_path: str = ""     # basalt --config only; suppresses --model/--alias
    extra_flags: str = ""


def _add_field(cmd: list[str], user_flags: list[str], names: tuple[str, ...], flag: str, value) -> None:
    """Append ``flag value`` unless the user already set one of ``names`` in extra_flags."""
    if value is not None and value != "" and value != 0 and value != -1 and not _user_set_flag(user_flags, *names):
        cmd.extend([flag, str(value)])


def _build_command(
    server_path: str,
    model_path: str,
    port: int,
    options: SpawnOptions | None = None,
    engine: str = ENGINE_LLAMA,
) -> list[str]:
    """Build the full server command list for the given engine."""
    import shlex

    options = options or SpawnOptions()
    user_flags = shlex.split(options.extra_flags) if options.extra_flags else []

    if normalize_engine(engine) == ENGINE_BASALT:
        # `basalt serve --model <pack.basalt> --alias <name> --port P
        # --max-running N` (Basalt docs). --config supplies its own model
        # list, so don't add --model/--alias when the user passed one.
        cmd = [server_path, "serve", "--port", str(port), "--host", "127.0.0.1"]
        if options.config_path and not _user_set_flag(user_flags, "--config"):
            cmd.extend(["--config", options.config_path])
        elif not _user_set_flag(user_flags, "--config"):
            cmd.extend(["--model", model_path])
            if not _user_set_flag(user_flags, "--alias"):
                cmd.extend(["--alias", Path(model_path).stem])
        # Default to 2 parallel requests (Basalt's own default is 1, which
        # would serialize every bucket); field and user flag both win.
        if _user_set_flag(user_flags, "--max-running"):
            pass
        elif options.parallel > 0:
            cmd.extend(["--max-running", str(options.parallel)])
        else:
            cmd.extend(["--max-running", "2"])
        _add_field(cmd, user_flags, ("--max-context",), "--max-context", options.max_context)
        _add_field(cmd, user_flags, ("--kv",), "--kv", options.kv)
        _add_field(cmd, user_flags, ("--kv-pool",), "--kv-pool", options.kv_pool)
        _add_field(cmd, user_flags, ("--vision",), "--vision", options.vision)
        _add_field(cmd, user_flags, ("--temperature", "--temp"), "--temperature", options.temperature)
        _add_field(cmd, user_flags, ("--top-p",), "--top-p", options.top_p)
        _add_field(cmd, user_flags, ("--top-k",), "--top-k", options.top_k)
        _add_field(cmd, user_flags, ("--min-p",), "--min-p", options.min_p)
        cmd.extend(user_flags)
        return cmd

    cmd = [
        server_path,
        "-m", model_path,
        "--port", str(port),
        "--host", "127.0.0.1",
        "--no-ui",       # disable web UI for speed
        "--no-warmup",   # skip empty warmup run
    ]

    # Only set a context size if the user didn't specify one
    if not _user_set_ctx(user_flags):
        cmd.extend(["-c", str(options.max_context)] if options.max_context > 0 else ["-c", "32000"])
    _add_field(cmd, user_flags, ("--parallel",), "--parallel", options.parallel)
    _add_field(cmd, user_flags, ("-ngl", "--ngl"), "-ngl", options.ngl)
    _add_field(cmd, user_flags, ("--temperature", "--temp"), "--temp", options.temperature)
    _add_field(cmd, user_flags, ("--top-p",), "--top-p", options.top_p)
    _add_field(cmd, user_flags, ("--top-k",), "--top-k", options.top_k)
    _add_field(cmd, user_flags, ("--min-p",), "--min-p", options.min_p)

    cmd.extend(user_flags)

    return cmd


def _wait_for_server(
    base_url: str,
    timeout: float = _SERVER_STARTUP_TIMEOUT,
    proc: subprocess.Popen | None = None,
    heartbeat_interval: float = 10.0,
    *,
    require_loaded: bool = False,
) -> bool:
    """Poll /health until the server responds, the timeout is reached, or the
    process exits early (a crashed server can never become healthy).

    Prints a heartbeat line every heartbeat_interval seconds so a slow model
    load (up to `timeout` seconds of console silence) looks alive instead of
    hung. Full load progress stays in the debug log - streaming all of the
    server's stderr to the console would be noise.
    """
    deadline = time.monotonic() + timeout
    start = time.monotonic()
    next_heartbeat = start + heartbeat_interval
    url = f"{base_url}/health"

    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            logger.error("Server process exited early (code=%s) - aborting health wait", proc.returncode)
            return False
        try:
            with request.urlopen(url, timeout=_HTTP_TIMEOUT) as resp:
                if resp.status == 200:
                    if not require_loaded:
                        return True
                    # Basalt answers /health 200 while still loading; only
                    # `loaded: true` means chat completions will work.
                    try:
                        if json.loads(resp.read().decode("utf-8")).get("loaded") is True:
                            return True
                    except (json.JSONDecodeError, ValueError):
                        pass
        except (error.URLError, ConnectionError, OSError):
            pass
        if time.monotonic() >= next_heartbeat:
            print(f"  ... still loading ({time.monotonic() - start:.0f}s / {timeout:.0f}s)")
            next_heartbeat += heartbeat_interval
        time.sleep(0.5)

    return False


_DRAIN_MAX_BYTES = 256 * 1024


class _PipeDrainer(Thread):
    """Continuously reads a subprocess pipe into a bounded buffer.

    llama-server logs its startup and every task to stderr. Windows anonymous
    pipes only buffer 4 KB, so without a reader the server's own threads block
    on write once the buffer fills: /health keeps answering (it never logs) but
    chat requests hang. Draining keeps the server unblocked and retains the
    last _DRAIN_MAX_BYTES of output for diagnostics.
    """

    def __init__(self, name: str, stream, on_chunk=None):
        super().__init__(name=name, daemon=True)
        self._stream = stream
        self._chunks: list[bytes] = []
        self._size = 0
        self._lock = Lock()
        # Optional callback invoked with each decoded chunk (e.g. to stream
        # output into a log file). Must be thread-safe and quick.
        self._on_chunk = on_chunk

    def run(self) -> None:
        while True:
            chunk = self._stream.read1(65536)
            if not chunk:
                break
            with self._lock:
                self._chunks.append(chunk)
                self._size += len(chunk)
                while self._size > _DRAIN_MAX_BYTES and len(self._chunks) > 1:
                    self._size -= len(self._chunks.pop(0))
            if self._on_chunk is not None:
                try:
                    self._on_chunk(chunk.decode("utf-8", errors="replace"))
                except Exception:
                    logger.exception("on_chunk callback failed (continuing to drain)")

    def tail(self, max_chars: int = 3000) -> str:
        """Return the tail of the captured output as text."""
        with self._lock:
            data = b"".join(self._chunks)
        return data.decode("utf-8", errors="replace")[-max_chars:]


class _ServerProcess:
    """A spawned inference server with drained output pipes and lifecycle helpers."""

    def __init__(self, proc: subprocess.Popen, port: int, on_stderr=None, engine: str = ENGINE_LLAMA):
        self.proc = proc
        self.port = port
        self.engine = normalize_engine(engine)
        self.base_url = f"http://127.0.0.1:{port}"
        self._stdout_drainer = _PipeDrainer("llama-server-stdout", proc.stdout)
        self._stderr_drainer = _PipeDrainer("llama-server-stderr", proc.stderr, on_chunk=on_stderr)

    @property
    def pid(self) -> int:
        return self.proc.pid

    def start_drainers(self) -> None:
        self._stdout_drainer.start()
        self._stderr_drainer.start()

    def stop_drainers(self) -> None:
        # The process is gone at this point, so pipes hit EOF and joins return fast.
        self._stdout_drainer.join(timeout=2)
        self._stderr_drainer.join(timeout=2)

    def stderr_tail(self, max_chars: int = 3000) -> str:
        return self._stderr_drainer.tail(max_chars)


def _engine_label(engine: str) -> str:
    """User-facing server name for the engine: 'basalt' or 'llama-server'."""
    return "basalt" if normalize_engine(engine) == ENGINE_BASALT else "llama-server"


def spawn_server(
    server_path: str,
    model_path: str,
    port: int,
    options: SpawnOptions | None = None,
    on_stderr=None,
    engine: str = ENGINE_LLAMA,
) -> _ServerProcess:
    """Start a llama-server subprocess with continuously drained output pipes.

    Raises FileNotFoundError if the binary is not found, or an OSError
    subclass if the process cannot be created.
    """
    cmd = _build_command(server_path, model_path, port, options, engine=engine)
    logger.info("%s command: %s", normalize_engine(engine), " ".join(cmd))

    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    label = _engine_label(engine)
    logger.info("%s started (pid=%s, port=%s)", label, proc.pid, port)
    print(f"  Started {label} (pid={proc.pid}, port={port})")

    sp = _ServerProcess(proc, port, on_stderr=on_stderr, engine=engine)
    sp.start_drainers()
    return sp


def _await_health(
    sp: _ServerProcess,
    timeout: float,
    emit,
    *,
    log_stderr_to_console: bool,
) -> bool:
    """Wait for /health and report the outcome to the console and ``emit``.

    On failure the server is killed and False is returned.
    ``log_stderr_to_console`` mirrors the stderr tail into ``logger`` when no
    debug sink is attached, so failures stay visible in the WebUI console.
    """
    print(f"  Waiting for server to start (timeout: {timeout:.0f}s)...")
    emit(f"  Waiting for server to start (timeout: {timeout:.0f}s)...")
    start = time.monotonic()

    if not _wait_for_server(sp.base_url, timeout=timeout, proc=sp.proc,
                            require_loaded=sp.engine == ENGINE_BASALT):
        elapsed = time.monotonic() - start
        print(f"  FAILED: Server did not become healthy within {timeout:.0f}s ({elapsed:.1f}s elapsed)")
        logger.error("Server did not become healthy within %.0fs", timeout)
        emit(f"  → server health check failed after {elapsed:.1f}s")
        stderr_tail = sp.stderr_tail(3000)
        if stderr_tail.strip():
            label = _engine_label(sp.engine)
            emit(f"  {label} stderr (last 3000 chars):\n{stderr_tail}")
            print(f"  Server stderr (last 500 chars):\n{stderr_tail[-500:]}")
            if log_stderr_to_console:
                logger.warning("%s stderr (last 2000 chars):\n%s", label, stderr_tail[-2000:])
        _kill_server(sp)
        return False

    elapsed = time.monotonic() - start
    print(f"  Server ready on port {sp.port} in {elapsed:.1f}s")
    emit(f"  Server ready on port {sp.port} in {elapsed:.1f}s")
    return True


def spawn_healthy_server(
    server_path: str,
    model_path: str,
    options: SpawnOptions | None = None,
    *,
    startup_timeout: float | None = None,
    on_stderr=None,
    on_debug=None,
    label: str = "",
    engine: str = ENGINE_LLAMA,
) -> _ServerProcess | None:
    """Start a llama-server and wait until it is healthy.

    Single spawn-wait-kill path shared by the WebUI integration,
    ``enhance_prompt`` and the test scripts. Progress is printed to stdout;
    ``on_stderr`` receives decoded stderr chunks; ``on_debug`` receives the
    diagnostic lines for a debug log sink (when absent the failure stderr
    tail goes to ``logger``); ``label`` is appended to the "Running
    llama-server" line. Returns the server handle, or None on failure (the
    server is already killed in that case).
    """
    timeout = float(_SERVER_STARTUP_TIMEOUT if startup_timeout is None else startup_timeout)
    port = _find_free_port()
    model_name = Path(model_path).name

    def _emit(line: str):
        if on_debug is not None:
            on_debug(line)

    engine = normalize_engine(engine)
    label_text = _engine_label(engine)
    print(f"\n  Running {label_text} (model: {model_name}, port: {port}){label}...")
    _emit(f"  Running {label_text} (model: {model_name}, port: {port}){label}...")

    try:
        sp = spawn_server(server_path, model_path, port, options, on_stderr=on_stderr, engine=engine)
    except FileNotFoundError:
        logger.error("%s not found at: %s", engine, server_path)
        print(f"  FAILED: {engine} not found at: {server_path}")
        _emit(f"  → {engine} not found at {server_path}")
        return None
    except Exception:
        logger.exception("Failed to start %s", engine)
        print(f"  FAILED: could not start {engine}")
        _emit(f"  → failed to start {engine}")
        return None

    if not _await_health(sp, timeout, _emit, log_stderr_to_console=on_debug is None):
        return None
    return sp


def _kill_server(sp: _ServerProcess | None):
    """Terminate the server subprocess, then stop the output drainers."""
    if sp is None:
        return

    pid = sp.pid
    label = _engine_label(sp.engine)
    logger.info("Killing %s (pid=%s)...", label, pid)
    print(f"  Killing {label} (pid={pid})...")
    try:
        sp.proc.terminate()
        try:
            sp.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.warning("%s (pid=%s) did not terminate, sending SIGKILL", label, pid)
            sp.proc.kill()
            sp.proc.wait(timeout=3)
    except Exception:
        logger.exception("Error stopping %s", label)
    finally:
        sp.stop_drainers()
        logger.info("%s (pid=%s) stopped.", label, pid)
        print(f"  {label} (pid={pid}) stopped.")


def _discover_model_name(base_url: str, engine: str = ENGINE_LLAMA) -> str:
    """Fetch the currently loaded model name from /v1/models.

    Prefers the model whose status is "loaded". Falls back to the first
    model in the list, then to "llama" if nothing is available.
    llama-server names may be full paths with a .gguf extension - stripped
    to the filename stem, since some builds reject paths/extensions in
    chat completions. Basalt ids are aliases, used verbatim: they can
    contain dots (e.g. `muse-glimmer-1.5-30b-code`), so stemming them
    would truncate the id.
    """
    def _clean_name(raw: str) -> str:
        """Strip .gguf extension and filesystem path, returning just the model filename."""
        p = Path(raw)
        name = p.stem  # strips .gguf if present
        return name or "llama"

    try:
        with request.urlopen(f"{base_url}/v1/models", timeout=_HTTP_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("data", [])
            # Prefer the loaded model
            for m in models:
                status = m.get("status", {})
                if isinstance(status, dict) and status.get("value") == "loaded":
                    return m.get("id", "llama") if normalize_engine(engine) == ENGINE_BASALT else _clean_name(m.get("id", "llama"))
            # Fallback: first model
            if models:
                return models[0].get("id", "llama") if normalize_engine(engine) == ENGINE_BASALT else _clean_name(models[0].get("id", "llama"))
    except (error.URLError, json.JSONDecodeError, KeyError):
        pass
    return "llama"


def _discover_slot_count(base_url: str, model_name: str, engine: str = ENGINE_LLAMA) -> int:
    """Determine how many parallel slots the server has for the model.

    Basalt reports it authoritatively as ``basalt.slots`` on the model's
    /v1/models row (its --max-running); /slots there lists the *shown*
    model's slots and ignores the model query, so prefer the row.
    llama-server has no such field, so it uses the /slots list length.
    Returns the number of slots (parallelism). Falls back to 1 if the
    endpoint is unavailable or returns an error.
    """
    if normalize_engine(engine) == ENGINE_BASALT:
        try:
            with request.urlopen(f"{base_url}/v1/models", timeout=_HTTP_TIMEOUT) as resp:
                for m in json.loads(resp.read().decode("utf-8")).get("data", []):
                    if m.get("id") == model_name:
                        slots = (m.get("basalt") or {}).get("slots")
                        if isinstance(slots, int) and slots >= 1:
                            logger.info("Discovered %d slot(s) from /v1/models basalt.slots", slots)
                            return slots
        except (error.URLError, json.JSONDecodeError, KeyError, OSError, ValueError):
            pass
    # Percent-encode: model names may contain spaces (GGUF file stems); a
    # raw space makes the request line invalid and urlopen raises
    # InvalidURL, which would escape the fallback below.
    try:
        with request.urlopen(
            f"{base_url}/slots?model={quote(model_name)}",
            timeout=_HTTP_TIMEOUT,
        ) as resp:
            slots = json.loads(resp.read().decode("utf-8"))
            if isinstance(slots, list):
                count = len(slots)
                logger.info("Discovered %d slot(s) from /slots", count)
                return max(count, 1)
    except (error.URLError, error.HTTPError, json.JSONDecodeError, OSError, ValueError):
        pass
    logger.info("/slots unavailable, defaulting to 1 slot")
    return 1


def _warmup_slot(base_url: str, data: bytes, slot_num: int, deadline: float) -> bool:
    """Warm up one parallel slot: retry a 1-token completion until it
    succeeds, or the overall warmup deadline is exceeded."""
    while time.monotonic() < deadline:
        req = request.Request(
            f"{base_url}/v1/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer no-key",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=15) as resp:
                resp.read()  # consume response
                logger.info("Chat endpoint warmup slot %d successful", slot_num)
                return True
        except error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            logger.warning(
                "Warmup slot %d got HTTP %s — retrying (%s)",
                slot_num,
                exc.code,
                body[:200],
            )
            time.sleep(1)
        except (error.URLError, OSError):
            time.sleep(0.5)

    return False


def _warmup_chat_endpoint(base_url: str, model_name: str, num_slots: int, engine: str = ENGINE_LLAMA):
    """Send minimal chat completions to warm up the chat handler and parallel slots.

    With --no-warmup + --parallel N, /health returns 200 before the chat
    endpoint is fully ready. The first real request can get HTTP 400.
    This sends tiny requests (1 token each) sequentially to ensure multiple
    slots are initialized — critical when --no-kv-unified is used because
    each slot has its own KV cache.
    """
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": _WARMUP_PROMPT}],
        "max_tokens": 1,
    }
    if normalize_engine(engine) == ENGINE_BASALT:
        payload["reasoning_effort"] = "none"
    data = json.dumps(payload).encode("utf-8")

    deadline = time.monotonic() + 30  # 30s max total for warmup
    for slot_num in range(num_slots):
        if time.monotonic() > deadline:
            logger.warning("Warmup deadline exceeded before slot %d — proceeding", slot_num)
            break
        if not _warmup_slot(base_url, data, slot_num, deadline):
            logger.warning("Warmup slot %d did not succeed — proceeding anyway", slot_num)

    logger.info("Chat endpoint warmup complete (warmed %d slot(s))", num_slots)
