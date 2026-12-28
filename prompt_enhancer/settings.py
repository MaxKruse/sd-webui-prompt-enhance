"""WebUI settings registration for the LLM prompt enhancer.

This file is intended for human reading and was written with the assistance of an LLM.
"""

from __future__ import annotations

from modules import shared
from prompt_enhancer.client import DEFAULT_REQUEST_TIMEOUT
from prompt_enhancer.server import _SERVER_STARTUP_TIMEOUT


def on_ui_settings():
    """Register settings in the WebUI Settings tab."""
    section = ("llama_enhance", "LLama Server Enhance")

    shared.opts.add_option(
        key="llama_enhance_engine",
        info=shared.OptionInfo(
            "llama",
            label="Inference engine: llama = llama.cpp llama-server (GGUF); basalt = Basalt serve (.basalt packs)",
            choices=["llama", "basalt"],
            section=section,
        ),
    )
    shared.opts.add_option(
        key="llama_enhance_server_path",
        info=shared.OptionInfo(
            "llama-server",
            label="Server binary path: Path to llama-server (llama) or basalt (basalt) (default: llama-server from PATH)",
            section=section,
        ),
    )
    shared.opts.add_option(
        key="llama_enhance_model_path",
        info=shared.OptionInfo(
            "",
            label="Model path: Full path to the .gguf model file (llama) or .basalt pack (basalt)",
            section=section,
        ),
    )
    shared.opts.add_option(
        key="llama_enhance_timeout",
        info=shared.OptionInfo(
            DEFAULT_REQUEST_TIMEOUT,
            label=f"Request timeout: Seconds to wait for a single LLM request before retrying (default: {DEFAULT_REQUEST_TIMEOUT})",
            section=section,
        ),
    )
    shared.opts.add_option(
        key="llama_enhance_startup_timeout",
        info=shared.OptionInfo(
            _SERVER_STARTUP_TIMEOUT,
            label=f"Server startup timeout: Seconds to wait for llama-server to load the model and become healthy (default: {_SERVER_STARTUP_TIMEOUT})",
            section=section,
        ),
    )
    shared.opts.add_option(
        key="llama_enhance_extra_flags",
        info=shared.OptionInfo(
            "",
            label="Inference flags: Extra flags for the engine (llama: -ngl 99 --temp 0.8; basalt: --max-running 4 --kv int8)",
            section=section,
        ),
    )
