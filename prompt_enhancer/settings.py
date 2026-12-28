"""WebUI settings registration for the LLM prompt enhancer.

This file is intended for human reading and was written with the assistance of an LLM.
"""

from __future__ import annotations

import gradio as gr

from modules import shared
from prompt_enhancer.client import DEFAULT_REQUEST_TIMEOUT
from prompt_enhancer.server import _SERVER_STARTUP_TIMEOUT


def _add(key, default, label, **kwargs):
    shared.opts.add_option(key=key, info=shared.OptionInfo(default, label=label, **kwargs))


def on_ui_settings():
    """Register settings in the WebUI Settings tab."""
    section = ("prompt_enhance", "Prompt Enhance")

    _add("prompt_enhance_engine", "llama",
         "Inference engine: llama = llama.cpp llama-server (GGUF); basalt = Basalt serve (.basalt packs)",
         component=gr.Dropdown, component_args={"choices": ["llama", "basalt"]}, section=section)
    _add("prompt_enhance_server_path", "llama-server",
         "Server binary path: Path to llama-server (llama) or basalt (basalt) (default: engine name from PATH)",
         section=section)
    _add("prompt_enhance_model_path", "",
         "Model path: Full path to the .gguf model file (llama) or .basalt pack (basalt)",
         section=section)
    _add("prompt_enhance_timeout", DEFAULT_REQUEST_TIMEOUT,
         f"Request timeout: Seconds to wait for a single LLM request before retrying (default: {DEFAULT_REQUEST_TIMEOUT})",
         section=section)
    _add("prompt_enhance_startup_timeout", _SERVER_STARTUP_TIMEOUT,
         f"Server startup timeout: Seconds to wait for the server to load the model and become healthy (default: {_SERVER_STARTUP_TIMEOUT})",
         section=section)
    _add("prompt_enhance_parallel", 0,
         "Parallel requests: Max concurrent requests (llama --parallel / basalt --max-running). 0 = engine default",
         section=section)
    # Floats need an explicit component: the host only auto-detects
    # str/int/bool defaults and raises "bad options item type" otherwise.
    _add("prompt_enhance_temperature", 0.0,
         "Temperature: Sampling temperature. 0 = server default",
         component=gr.Number, component_args={"precision": 2}, section=section)
    _add("prompt_enhance_top_p", 0.0,
         "Top-p: Nucleus sampling threshold. 0 = server default",
         component=gr.Number, component_args={"precision": 2}, section=section)
    _add("prompt_enhance_top_k", 0,
         "Top-k: Sampling top-k. 0 = server default", section=section)
    _add("prompt_enhance_min_p", 0.0,
         "Min-p: Sampling min-p threshold. 0 = server default",
         component=gr.Number, component_args={"precision": 2}, section=section)
    _add("prompt_enhance_max_context", 0,
         "Max context: Context size in tokens (llama -c / basalt --max-context). 0 = server default",
         section=section)
    _add("prompt_enhance_ngl", -1,
         "GPU layers (llama only): -ngl value. -1 = server default", section=section)
    _add("prompt_enhance_kv", "",
         "KV cache type (basalt only): fp16, int8, nvfp4, k8v4, or k8v5. Empty = server default",
         component=gr.Dropdown, component_args={"choices": ["", "fp16", "int8", "nvfp4", "k8v4", "k8v5"]},
         section=section)
    _add("prompt_enhance_kv_pool", "",
         "KV pool mode (basalt only): on (grows/shrinks), full (all slots' KV allocated at start), "
         "or a token count floor (e.g. 300000). Empty = server default (on)",
         component=gr.Dropdown, component_args={"choices": ["", "on", "full"]}, section=section)
    _add("prompt_enhance_vision", "off",
         "Vision input (basalt only): off (default, text-only enhancement), dynamic, or cpu",
         component=gr.Dropdown, component_args={"choices": ["off", "dynamic", "cpu"]}, section=section)
    _add("prompt_enhance_config_path", "",
         "Basalt config file (basalt only): JSON config with its own model list; suppresses the model path. Empty = single model",
         section=section)
    _add("prompt_enhance_extra_flags", "",
         "Extra flags: Additional engine flags, appended last and overriding the fields above",
         section=section)
