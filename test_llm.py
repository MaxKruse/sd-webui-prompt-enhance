#!/usr/bin/env python3
"""Standalone test for the prompt enhancement pipeline (llama-server or basalt).

Usage:
    python test_llm.py [OPTIONS]

Examples:
    # Single-prompt test (default)
    python test_llm.py --preset anima --model C:/models/my-model.gguf

    # Batch test with multiple prompts
    python test_llm.py --mode batch --preset anima --model C:/models/my-model.gguf \\
        --prompts "a cat on a windowsill" "sunset over mountains" "cyberpunk city street"

    # Batch test reading prompts from a file (one per line)
    python test_llm.py --mode batch --preset anima --model C:/models/my-model.gguf \\
        --prompts-file prompts.txt

    # Inline system prompt
    python test_llm.py --system "You are a prompt enhancer." --model C:/models/my-model.gguf

    # Custom flags
    python test_llm.py --preset anima --model C:/models/my-model.gguf --flags "-ngl 99 --temp 0.5"

    # Longer server startup timeout (large models / slow disk, default 60s)
    python test_llm.py --preset anima --model C:/models/my-model.gguf --startup-timeout 120

    # Dry run (show command only, don't execute)
    python test_llm.py --preset anima --model C:/models/my-model.gguf --dry-run
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

# Resolve paths relative to this script's directory
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

from prompt_enhancer.batching import (
    _batch_chat_completions,
)
from prompt_enhancer.client import (
    enhance_prompt,
)
from prompt_enhancer.presets import (
    NEGATIVES_IGNORED_PRESETS,
    PRESETS_DIR,
    list_presets,
    load_preset,
    negatives_ignored,
)
from prompt_enhancer.server import (
    _PORT_RANGE,
    _build_command,
    _discover_model_name,
    _discover_slot_count,
    _kill_server,
    _warmup_chat_endpoint,
    SpawnOptions,
    normalize_engine,
    spawn_healthy_server,
)


def _print_header(text: str):
    print(f"\n{'=' * 60}")
    print(f"  {text}")
    print(f"{'=' * 60}")


def _print_section(title: str, value: str, *, indent: int = 2):
    pad = " " * indent
    lines = value.split("\n")
    print(f"\n{pad}{title}:")
    for line in lines:
        print(f"{pad}  {line}")


def test_preset_loading():
    _print_header("Preset Discovery")

    presets = list_presets()
    print(f"\nPresets directory: {PRESETS_DIR}")
    print(f"Found {len(presets)} preset(s): {presets or '(none)'}")

    if not presets:
        print("\n  No presets found. Create a .txt file in the presets/ directory.")
        print(f"  e.g.  {PRESETS_DIR / 'default.txt'}")
        return None

    # The negatives-ignored set must only reference presets that exist,
    # otherwise a renamed preset would silently stop the skip behavior.
    missing = [name for name in sorted(NEGATIVES_IGNORED_PRESETS) if name not in presets]
    if missing:
        print(f"\n  ERROR: NEGATIVES_IGNORED_PRESETS references unknown preset(s): {missing}")
        sys.exit(1)
    print(f"  Negatives-ignored presets (negative enhancement is skipped for these): {sorted(NEGATIVES_IGNORED_PRESETS)}")
    if not (negatives_ignored("flux-dev") and not negatives_ignored("anima")):
        print("  ERROR: negatives_ignored() predicates wrong")
        sys.exit(1)

    return presets


def test_command_build(server_path: str, model_path: str, options: SpawnOptions, engine: str = "llama"):
    _print_header("Command Construction")

    port = random.choice(_PORT_RANGE)  # dummy port for dry-run display
    cmd = _build_command(server_path, model_path, port, options, engine=engine)

    print(f"\n  Binary:        {cmd[0]}")
    print(f"  Model:         {model_path}")
    print(f"  Options:       {options}")

    print("\n  Full command (shell):")
    print(f"    {' '.join(cmd)}")

    print("\n  Full command (JSON):")
    print(f"    {json.dumps(cmd, indent=4)}")

    return cmd


def test_binary_exists(server_path: str):
    _print_header("Binary Check")

    # Try as absolute path first, then PATH lookup
    p = Path(server_path)
    if p.is_file():
        print(f"  Found: {p.resolve()}")
        return True

    import shutil
    found = shutil.which(server_path)
    if found:
        print(f"  Found via PATH: {found}")
        return True

    print(f"  NOT FOUND: {server_path}")
    print("  Check that the server binary exists at that path or is in your PATH.")
    return False


def test_model_exists(model_path: str):
    _print_header("Model Check")

    p = Path(model_path)
    if p.is_file():
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"  Found: {p.resolve()} ({size_mb:.1f} MB)")
        return True

    print(f"  NOT FOUND: {model_path}")
    return False


def test_single(
    server_path: str,
    model_path: str,
    system_prompt: str,
    user_prompt: str,
    options: SpawnOptions,
    request_timeout: float = 120,
    startup_timeout: float | None = None,
    engine: str = "llama",
):
    """Single-prompt mode: start server, send one prompt, kill server."""
    _print_header("Live Inference Test (Single Prompt)")

    start = time.monotonic()

    result = enhance_prompt(
        server_path=server_path,
        model_path=model_path,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        options=options,
        request_timeout=request_timeout,
        startup_timeout=startup_timeout,
        engine=engine,
    )

    elapsed = time.monotonic() - start

    if result and result.content:
        print(f"  Success in {elapsed:.1f}s")
        _print_section("Enhanced prompt", result.content)
    else:
        print(f"\n  FAILED after {elapsed:.1f}s — check logs above for details.")

    return result


def _start_server(server_path: str, model_path: str, options: SpawnOptions, startup_timeout: float | None = None, engine: str = "llama"):
    """Start a server (with drained output pipes) and return
    (base_url, sp) or (None, None) on failure."""
    sp = spawn_healthy_server(server_path, model_path, options, startup_timeout=startup_timeout, engine=engine)
    if sp is None:
        return None, None
    return sp.base_url, sp


def test_batch(
    server_path: str,
    model_path: str,
    system_prompt: str,
    user_prompts: list[str],
    options: SpawnOptions,
    request_timeout: float = 120,
    concurrency: int = 0,
    startup_timeout: float | None = None,
    engine: str = "llama",
):
    """Batch mode: start ONE server, send prompts in buckets, collect all, kill.

    Mirrors the production pipeline: prompts run in strict buckets of
    max(server slots, --concurrency), and each bucket after the first
    receives the previous bucket's prompts as a "do not repeat, vary" reference.
    """
    _print_header(f"Live Inference Test (Batch — {len(user_prompts)} prompt(s))")

    # Start a single server
    base_url, server_proc = _start_server(server_path, model_path, options, startup_timeout, engine=engine)
    if not base_url:
        return None

    # Build indexed prompt list
    prompts_to_enhance = list(enumerate(user_prompts))

    # Discover the loaded model name and parallel slot count
    model_name = _discover_model_name(base_url, engine=engine)
    slot_count = _discover_slot_count(base_url, model_name, engine=engine)
    bucket_size = concurrency or slot_count
    num_buckets = (len(prompts_to_enhance) + bucket_size - 1) // bucket_size

    # Warm up the chat endpoint - /health returns 200 before parallel slots
    # are initialized, causing HTTP 400 on the first real request.
    _warmup_chat_endpoint(base_url, model_name, num_slots=slot_count, engine=engine)

    # Send prompts in buckets with cross-bucket variation
    print(
        f"  Sending {len(prompts_to_enhance)} prompt(s) in {num_buckets} bucket(s) of {bucket_size} "
        f"(server slots: {slot_count}, cross-bucket variation enabled) ..."
    )
    start = time.monotonic()
    try:
        results = _batch_chat_completions(
            base_url, model_name, system_prompt, prompts_to_enhance,
            max_concurrent=bucket_size,
            request_timeout=request_timeout,
            vary_across_buckets=True,
            engine=engine,
        )
    finally:
        # Kill the server even if the batch raised: never leak a
        # GPU-resident llama-server from the test harness.
        elapsed = time.monotonic() - start
        _kill_server(server_proc)

    # Display results
    result_map = {idx: chat_result for idx, chat_result in results}
    success_count = 0
    for idx, original in enumerate(user_prompts):
        chat_result = result_map.get(idx)
        print(f"\n  --- Prompt {idx + 1} ---")
        print(f"  Input:  {original}")
        if chat_result and chat_result.content:
            print(f"  Output: {chat_result.content}")
            print(f"  ({len(chat_result.content)} chars, {chat_result.completion_tokens} tokens)")
            success_count += 1
        else:
            print("  Output: (FAILED)")

    print(f"\n  Total time: {elapsed:.1f}s")
    print(f"  Results: {success_count}/{len(user_prompts)} succeeded")

    return result_map


def main():
    parser = argparse.ArgumentParser(
        description="Test the prompt enhancement pipeline (llama-server or basalt).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["single", "batch"],
        default="single",
        help="Test mode: single (one prompt, default) or batch (multiple prompts, parallel)",
    )
    parser.add_argument("--preset", type=str, help="Preset name (without .txt)")
    parser.add_argument("--system", type=str, help="Inline system prompt (overrides --preset)")
    parser.add_argument(
        "--prompt",
        type=str,
        default="a cat sitting on a windowsill",
        help="Test user prompt (single mode, or first prompt in batch mode)",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="*",
        help="Additional prompts for batch mode (combined with --prompt)",
    )
    parser.add_argument(
        "--prompts-file",
        type=str,
        help="File with one prompt per line for batch mode (appended to --prompt / --prompts)",
    )
    parser.add_argument("--engine", choices=["llama", "basalt"], default="llama",
                        help="Inference engine (default: llama)")
    parser.add_argument("--model", type=str, help="Path to .gguf model file (llama) or .basalt pack (basalt)")
    parser.add_argument("--server", type=str, default=None, help="Server binary path (default: basalt for --engine basalt, else llama-server)")
    parser.add_argument("--flags", type=str, default="", help="Extra engine flags (appended last, override the fields below)")
    parser.add_argument("--parallel", type=int, default=0, help="Parallel requests (0 = engine default)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = server default)")
    parser.add_argument("--top-p", type=float, default=0.0, help="Nucleus sampling threshold (0 = server default)")
    parser.add_argument("--top-k", type=int, default=0, help="Sampling top-k (0 = server default)")
    parser.add_argument("--min-p", type=float, default=0.0, help="Sampling min-p threshold (0 = server default)")
    parser.add_argument("--max-context", type=int, default=0, help="Context size in tokens (0 = server default)")
    parser.add_argument("--ngl", type=int, default=-1, help="GPU layers, llama only (-1 = server default)")
    parser.add_argument("--kv", type=str, default="", help="KV cache type, basalt only (fp16, int8, nvfp4, k8v4, k8v5)")
    parser.add_argument("--kv-pool", type=str, default="", help="KV pool mode, basalt only (on, full, or token count)")
    parser.add_argument("--vision", type=str, default="off", help="Vision input, basalt only (off, dynamic, cpu)")
    parser.add_argument("--config", type=str, default="", help="Basalt config file (suppresses --model/--alias)")
    parser.add_argument("--dry-run", action="store_true", help="Build command but don't execute")
    parser.add_argument(
        "--timeout",
        type=float,
        default=120,
        help="Seconds to wait for a single LLM request before retrying (default: 120)",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for the server to load the model (default: 60)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=0,
        help="Bucket size for batch mode (default: 0 = use server's parallel slot count)",
    )

    args = parser.parse_args()

    # --- Preset loading ---
    presets = test_preset_loading()

    # Resolve system prompt
    system_prompt = args.system
    if not system_prompt and args.preset:
        system_prompt = load_preset(args.preset)
        if not system_prompt:
            print(f"\nError: Preset '{args.preset}' not found.")
            if presets:
                print(f"Available presets: {presets}")
            sys.exit(1)
    elif not system_prompt:
        system_prompt = "You are a Stable Diffusion prompt enhancer. Expand the given prompt with vivid visual details. Output ONLY the enhanced prompt."
        print("\n  (No preset or --system given, using fallback)")

    _print_section("Active system prompt", system_prompt)

    # --- Collect prompts ---
    user_prompts = [args.prompt]
    if args.prompts:
        user_prompts.extend(args.prompts)
    if args.prompts_file:
        pf = Path(args.prompts_file)
        if pf.is_file():
            file_prompts = [line.strip() for line in pf.read_text(encoding="utf-8").splitlines() if line.strip()]
            user_prompts.extend(file_prompts)
            print(f"\n  Loaded {len(file_prompts)} prompt(s) from {args.prompts_file}")
        else:
            print(f"\nWarning: prompts file not found: {args.prompts_file}")

    if args.mode == "batch":
        _print_header(f"Batch Mode — {len(user_prompts)} prompt(s)")
    else:
        _print_header("Single Mode")

    for idx, p in enumerate(user_prompts):
        print(f"  [{idx + 1}] {p}")

    # --- Command construction ---
    # test_command_build prints the command; the return value is unused here.
    args.server = args.server or ("basalt" if args.engine == "basalt" else "llama-server")
    spawn_options = SpawnOptions(
        parallel=args.parallel, temperature=args.temperature, top_p=args.top_p,
        top_k=args.top_k, min_p=args.min_p, max_context=args.max_context,
        ngl=args.ngl, kv=args.kv, kv_pool=args.kv_pool, vision=args.vision, config_path=args.config, extra_flags=args.flags,
    )
    _ = test_command_build(
        server_path=args.server,
        model_path=args.model or "",
        options=spawn_options,
        engine=normalize_engine(args.engine),
    )

    if args.dry_run:
        _print_header("Dry Run — Stopping here")
        print("\n  Command built successfully. Use without --dry-run to execute.")
        return

    # --- Pre-flight checks ---
    if not test_binary_exists(args.server):
        print("\n  Skipping live test (binary not found).")
        return

    if not args.model:
        print("\n  Skipping live test (--model not provided).")
        return

    if not test_model_exists(args.model):
        print("\n  Skipping live test (model not found).")
        return

    # --- Live inference ---
    if args.mode == "batch":
        test_batch(
            server_path=args.server,
            model_path=args.model,
            system_prompt=system_prompt,
            user_prompts=user_prompts,
            options=spawn_options,
            request_timeout=args.timeout,
            concurrency=args.concurrency,
            startup_timeout=args.startup_timeout,
            engine=args.engine,
        )
    else:
        test_single(
            server_path=args.server,
            model_path=args.model,
            system_prompt=system_prompt,
            user_prompt=user_prompts[0],
            options=spawn_options,
            request_timeout=args.timeout,
            startup_timeout=args.startup_timeout,
            engine=args.engine,
        )

    _print_header("All tests complete")


if __name__ == "__main__":
    main()
