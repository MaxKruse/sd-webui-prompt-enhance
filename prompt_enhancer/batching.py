"""Batched chat completions against llama-server (aiohttp, strict buckets).

Sends multiple prompts in strict buckets of ``max_concurrent``: a whole
bucket must finish before the next one starts, so the server's parallel
slots stay busy without unbounded overlap. With ``vary_across_buckets``,
every bucket after the first receives the previous bucket's prompts
(enhanced text where available, original after a failure) as a "do not
repeat, vary" reference appended to the system prompt.

Host-independent, but requires ``aiohttp``. Single-request logic and the
shared retry policy live in ``prompt_enhancer.client``.
"""

from __future__ import annotations

import asyncio
import logging
import time

import aiohttp

from prompt_enhancer.stats import aggregate_batch

from prompt_enhancer.client import (
    _MAX_CHAT_RETRIES,
    DEFAULT_REQUEST_TIMEOUT,
    ChatResult,
    _clean_http_error,
    _completion_payload,
    _describe_error,
    _is_transient_error,
    _parse_completion_response,
    _print_lock,
    _retry_backoff,
)

logger = logging.getLogger(__name__)


async def _send_chat_request_async(
    session: aiohttp.ClientSession,
    base_url: str,
    payload: dict,
    request_timeout: float,
) -> tuple[ChatResult | None, str | None, BaseException | None]:
    """Single aiohttp attempt against /v1/chat/completions (no retry).

    Returns (ChatResult, None, None) on success; on failure the error is
    pre-described (the HTTP body is only readable while the response is
    open) and returned as (None, message, exception).
    """
    body = ""
    started = time.monotonic()
    try:
        async with session.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            headers={"Authorization": "Bearer no-key"},
            timeout=aiohttp.ClientTimeout(total=request_timeout),
        ) as resp:
            try:
                resp.raise_for_status()
            except aiohttp.ClientResponseError:
                # Response is still open: read the body for diagnostics.
                # (ClientResponseError does not expose it.) Read enough to
                # cover the full JSON error object so _clean_http_error can
                # parse it (localhost traffic - size is irrelevant).
                try:
                    body = (await resp.read()).decode("utf-8", errors="replace")[:2000]
                except Exception:
                    body = "<unreadable>"
                raise
            result = await resp.json(content_type=None)
            return _parse_completion_response(result, wall_ms=(time.monotonic() - started) * 1000), None, None
    except aiohttp.ClientResponseError as exc:
        return None, _clean_http_error(exc.status, body), exc
    except Exception as exc:
        return None, _describe_error(exc), exc


def _print_final_status(index: int, result: ChatResult, last_error: str | None) -> None:
    """Print the one-line metrics status for a finished request (no content)."""
    with _print_lock:
        if result.content:
            print(
                f"  Prompt {index + 1}: {len(result.content)} chars, {result.completion_tokens} tokens, "
                f"{result.generation_tps:.1f} tok/s "
                f"(prompt {result.prompt_ms:.0f}ms, decode {result.predicted_ms:.0f}ms, "
                f"wall {result.wall_ms:.0f}ms, {result.attempts} attempt(s))"
            )
        else:
            reason = last_error or "unknown"
            print(f"  Prompt {index + 1}: empty/failed response ({reason})")


async def _chat_completion_async(
    session: aiohttp.ClientSession,
    base_url: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    index: int,
    *,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    engine: str = "llama",
) -> tuple[int, ChatResult]:
    """Send one chat completion via aiohttp with the shared retry policy.
    Returns (index, ChatResult); every status line carries the index
    because bucket requests fail concurrently."""
    payload = _completion_payload(model_name, system_prompt, user_prompt, engine=engine)

    result = ChatResult()
    last_error: str | None = None

    for attempt in range(1, _MAX_CHAT_RETRIES + 1):
        chat_result, last_error, exc = await _send_chat_request_async(
            session, base_url, payload, request_timeout
        )
        if chat_result is not None:
            chat_result.attempts = attempt
            result = chat_result
            break

        logger.error("Prompt %d: request failed (attempt %d/%d): %s", index + 1, attempt, _MAX_CHAT_RETRIES, last_error)
        with _print_lock:
            print(f"  Prompt {index + 1}: request failed (attempt {attempt}/{_MAX_CHAT_RETRIES}): {last_error}")

        if not _is_transient_error(exc):
            logger.error("Error is not transient - not retrying")
            break

        # Retry with exponential backoff (skip sleep on last attempt).
        if attempt < _MAX_CHAT_RETRIES:
            backoff = _retry_backoff(attempt)
            logger.info("Retrying in %.1fs...", backoff)
            with _print_lock:
                print(f"  Retrying in {backoff:.0f}s...")
            await asyncio.sleep(backoff)

    if not result.content:
        result.error = last_error or "all retries failed"

    _print_final_status(index, result, last_error)
    return index, result


def _plan_buckets(prompts: list[tuple[int, str]], bucket_size: int) -> list[list[tuple[int, str]]]:
    """Split prompts into consecutive buckets of bucket_size (last may be shorter)."""
    bucket_size = max(1, bucket_size)
    return [prompts[i:i + bucket_size] for i in range(0, len(prompts), bucket_size)]


def _variation_reference_block(previous_texts: list[str]) -> str:
    """Build the system-prompt addendum that references the previous bucket's prompts.

    The LLM sees what the previous bucket already produced, so it can vary
    mood, lighting, environment, pose, and composition instead of repeating
    the same scene. Whitespace is collapsed so each reference stays on one
    numbered line.
    """
    numbered = "\n".join(
        f"{n}. {' '.join(text.split())}" for n, text in enumerate(previous_texts, start=1)
    )
    return (
        "\n\n## Previous Batch Reference\n"
        "The following prompts were already enhanced and generated in the immediately preceding batch of this job:\n"
        f"{numbered}\n"
        "Do not repeat any of them exactly, and avoid near-duplicates of their mood, lighting, "
        "environment, pose, action, and composition. Introduce fresh variation while staying "
        "faithful to the user's original intent in the current request."
    )


async def _run_bucket(
    session: aiohttp.ClientSession,
    base_url: str,
    model_name: str,
    bucket_system: str,
    bucket: list[tuple[int, str]],
    request_timeout: float,
    bucket_num: int,
    bucket_count: int,
    has_reference: bool,
    engine: str = "llama",
) -> list[tuple[int, ChatResult]]:
    """Run one strict bucket: all its requests finish before the next starts."""
    logger.info(
        "Bucket %d/%d: %d prompt(s)%s",
        bucket_num + 1, bucket_count, len(bucket),
        " (with previous-bucket reference)" if has_reference else "",
    )
    started = time.monotonic()
    results = await asyncio.gather(
        *[
            _chat_completion_async(
                session, base_url, model_name, bucket_system, prompt, idx,
                request_timeout=request_timeout, engine=engine,
            )
            for idx, prompt in bucket
        ]
    )
    elapsed_ms = (time.monotonic() - started) * 1000
    tokens = sum(r.completion_tokens for _, r in results if r.content)
    print(f"  Bucket {bucket_num + 1}/{bucket_count}: {len(results)} prompt(s) in {elapsed_ms / 1000:.1f}s "
          f"({tokens} tokens, {tokens / (elapsed_ms / 1000):.1f} tok/s wall)")
    return list(results)


def _batch_chat_completions(
    base_url: str,
    model_name: str,
    system_prompt: str,
    prompts: list[tuple[int, str]],
    *,
    max_concurrent: int | None = None,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    vary_across_buckets: bool = False,
    engine: str = "llama",
    label: str = "Batch",
    stats_out: dict | None = None,
) -> list[tuple[int, ChatResult]]:
    """Send multiple chat completion requests concurrently using aiohttp.

    See the module docstring for the bucket semantics. Returns a list of
    (original_index, ChatResult) tuples, in input order.
    """
    bucket_size = max_concurrent if max_concurrent else max(len(prompts), 1)
    buckets = _plan_buckets(prompts, bucket_size)

    async def _run() -> list[tuple[int, ChatResult]]:
        connector = aiohttp.TCPConnector(limit=bucket_size, force_close=False)
        all_results: list[tuple[int, ChatResult]] = []
        slot_entries: list[tuple[int, ChatResult]] = []
        previous_texts: list[str] = []
        batch_started = time.monotonic()

        async with aiohttp.ClientSession(connector=connector) as session:
            for bucket_num, bucket in enumerate(buckets):
                has_reference = vary_across_buckets and bool(previous_texts)
                bucket_system = (
                    system_prompt + _variation_reference_block(previous_texts)
                    if has_reference
                    else system_prompt
                )
                results = await _run_bucket(
                    session, base_url, model_name, bucket_system, bucket,
                    request_timeout, bucket_num, len(buckets), has_reference, engine,
                )
                all_results.extend(results)
                # Slot = position within the bucket (dispatch order).
                slot_entries.extend((pos, r) for pos, (_, r) in enumerate(results))
                # What the next bucket should reference: the enhanced text
                # actually used, or the original prompt where enhancement failed.
                previous_texts = [
                    chat_result.content or original
                    for (_, original), (_, chat_result) in zip(bucket, results)
                ]

        elapsed_ms = (time.monotonic() - batch_started) * 1000
        stats = aggregate_batch(label, slot_entries, elapsed_ms)
        print(stats.format())
        if stats_out is not None:
            stats_out["stats"] = stats
        return all_results

    return asyncio.run(_run())
