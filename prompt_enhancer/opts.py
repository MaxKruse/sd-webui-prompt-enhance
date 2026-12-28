"""Host-dependent settings access for the LLM prompt enhancer.

Reads ``shared.opts`` defensively (getattr with defaults / ``or``
fallbacks): a missing option (other fork, DP extension absent) degrades
to a default instead of crashing the generation.

One of the two modules allowed to import host ``modules.*`` (the other is
``prompt_enhancer.settings``) - everything else in the package stays
host-independent so the logic can be tested standalone.
"""

from __future__ import annotations

import logging
import math

from modules import shared
from prompt_enhancer.client import DEFAULT_REQUEST_TIMEOUT
from prompt_enhancer.prompts import assemble_system_prompt

# spawn_healthy_server is imported under an alias: the settings-backed
# wrapper below keeps the public name `spawn_healthy_server`, and a
# same-name import would be shadowed by that def - making the wrapper
# call itself (TypeError) instead of the server.py helper.
from prompt_enhancer.server import (
    _SERVER_STARTUP_TIMEOUT,
    SpawnOptions,
    normalize_engine,
)
from prompt_enhancer.server import (
    spawn_healthy_server as _spawn_server_impl,
)

logger = logging.getLogger(__name__)


def _get_opt(new_key: str, default=None):
    """Read a setting by its current key, falling back to the pre-rename
    ``llama_enhance_*`` key so existing config files keep their values."""
    value = getattr(shared.opts, new_key, None)
    if value is not None:
        return value
    legacy = "llama_enhance_" + new_key.removeprefix("prompt_enhance_")
    if legacy != new_key:
        return getattr(shared.opts, legacy, default)
    return default


def _coerce_number(value, default, option_name: str):
    """Coerce a numeric setting, falling back to the default when invalid."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        logger.warning("Invalid %s value %r - falling back to %s", option_name, value, default)
        return default
    if not math.isfinite(number):
        logger.warning("Invalid %s value %r (must be finite) - falling back to %s", option_name, value, default)
        return default
    return int(number) if isinstance(default, int) else number


def _coerce_timeout(value, default: float, option_name: str) -> float:
    """Coerce a settings timeout to a positive, finite float (seconds).

    Missing, non-numeric, zero, negative or non-finite (inf/nan) values fall
    back to the default with a warning - a non-positive timeout would make
    the wait loop expire immediately or silently change behavior (``or``-
    based defaults treat 0 as "unset" but let negatives through), and inf
    means "wait forever" while nan breaks every timeout comparison.
    """
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        logger.warning(
            "Invalid %s value %r - falling back to %ss", option_name, value, default,
        )
        return float(default)
    if seconds <= 0 or not math.isfinite(seconds):
        logger.warning(
            "Invalid %s value %r (must be a positive, finite number) - falling back to %ss",
            option_name, value, default,
        )
        return float(default)
    return seconds


def read_request_timeout() -> float:
    """Read the per-request LLM timeout from settings (seconds)."""
    return _coerce_timeout(
        _get_opt("prompt_enhance_timeout", DEFAULT_REQUEST_TIMEOUT),
        DEFAULT_REQUEST_TIMEOUT,
        "prompt_enhance_timeout",
    )


def read_startup_timeout() -> float:
    """Read the server startup timeout from settings (seconds)."""
    return _coerce_timeout(
        _get_opt("prompt_enhance_startup_timeout", _SERVER_STARTUP_TIMEOUT),
        _SERVER_STARTUP_TIMEOUT,
        "prompt_enhance_startup_timeout",
    )


def read_engine() -> str:
    """The inference engine: 'basalt' or 'llama' (default for anything else)."""
    return normalize_engine(_get_opt("prompt_enhance_engine", "llama"))


def read_server_path() -> str:
    """The server binary path; defaults to 'basalt' for the basalt engine,
    'llama-server' otherwise (both from PATH)."""
    explicit = _get_opt("prompt_enhance_server_path", "") or ""
    if explicit:
        return explicit
    return "basalt" if read_engine() == "basalt" else "llama-server"


def read_model_path() -> str:
    """The configured model path (.gguf or .basalt; "" if unset)."""
    return _get_opt("prompt_enhance_model_path", "") or ""


def read_extra_flags() -> str:
    """Extra engine flags from settings."""
    return _get_opt("prompt_enhance_extra_flags", "") or ""


def read_spawn_options() -> SpawnOptions:
    """Build SpawnOptions from the structured Settings fields."""
    def num(key, default):
        return _coerce_number(_get_opt(key, default), default, key)

    return SpawnOptions(
        parallel=max(0, num("prompt_enhance_parallel", 0)),
        temperature=max(0.0, num("prompt_enhance_temperature", 0.0)),
        top_p=max(0.0, num("prompt_enhance_top_p", 0.0)),
        top_k=max(0, num("prompt_enhance_top_k", 0)),
        min_p=max(0.0, num("prompt_enhance_min_p", 0.0)),
        max_context=max(0, num("prompt_enhance_max_context", 0)),
        ngl=num("prompt_enhance_ngl", -1),
        kv=_get_opt("prompt_enhance_kv", "") or "",
        kv_pool=_get_opt("prompt_enhance_kv_pool", "") or "",
        vision=_get_opt("prompt_enhance_vision", "off") or "off",
        config_path=_get_opt("prompt_enhance_config_path", "") or "",
        extra_flags=read_extra_flags(),
    )


def read_dp_separators() -> tuple[str, str, str]:
    """Read the Dynamic Prompts separators (variant start/end, wildcard wrap)."""
    v_start = getattr(shared.opts, "dp_parser_variant_start", "{") or "{"
    v_end = getattr(shared.opts, "dp_parser_variant_end", "}") or "}"
    wc_wrap = getattr(shared.opts, "dp_parser_wildcard_wrap", "__") or "__"
    return v_start, v_end, wc_wrap


def build_system_prompts(
    preset_content: str,
    *,
    width: int,
    height: int,
    hires: bool,
    base_width: int,
    base_height: int,
    negative_instruction: str | None = None,
) -> tuple[str, str | None]:
    """Assemble the positive (and negative) system prompts for one generation.

    Appends the resolution context to the preset. No wildcard-preservation
    note: this extension runs after sd-dynamic-prompts (see metadata.ini),
    so the prompt it enhances never contains unexpanded wildcards.
    """
    return assemble_system_prompt(
        preset_content,
        width=width,
        height=height,
        hires=hires,
        base_width=base_width,
        base_height=base_height,
        negative_instruction=negative_instruction,
    )


def spawn_healthy_server(on_debug, label: str = ""):
    """Start the engine server and wait until it becomes healthy.

    Wires in the WebUI-specific bits: the user-configured startup timeout
    and the debug-log sink (server stderr streamed in as
    ``[<engine>]`` lines, plus the same diagnostic lines the helper
    prints). Returns the server handle, or None on failure (already killed).
    """

    def _on_stderr(chunk: str):
        for line in chunk.rstrip("\n").split("\n"):
            if line.strip():
                on_debug(f"  [{read_engine()}] {line}")

    return _spawn_server_impl(
        read_server_path(),
        read_model_path(),
        read_spawn_options(),
        startup_timeout=read_startup_timeout(),
        on_stderr=_on_stderr,
        on_debug=on_debug,
        label=label,
        engine=read_engine(),
    )
