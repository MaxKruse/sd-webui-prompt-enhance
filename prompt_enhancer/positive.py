"""Positive-prompt enhancement validation.

Pure logic, host-independent (stdlib only). Consumed by prompt_enhancer.flow
(the Once and Per-image pipelines) and by test_positive.py.

The LLM's positive output is checked before it reaches the generation
pipeline, mirroring negative.py's validate_negative_output: a model refusal
or a near-echo of the user's original prompt is rejected, and the original
prompt is kept for that image (the same graceful degradation every other
failure path uses). The refusal patterns and the Jaccard echo metric are
adapted from the ComfyUI-LlamaServer-Helpers enhancer, which solves the
same local-llama-server problem domain.

Content-neutral by design (NSFW-safe): the gates target model boilerplate
(refusals) and non-answers (echoes), never subject matter. An explicit
enhancement passes as long as it actually adds something - the echo metric
measures overlap over the UNION of word tokens, so a faithful expansion
that keeps every original word still scores low and passes. There is no
minimum-word floor either: prompt-length policy lives in the presets, and
a fixed floor would reject legitimate short enhancements.

Known, accepted false-positive edge: the first-person refusal phrases can
match quoted speech inside a prompt (e.g. a speech bubble reading "I'm
sorry"). A rejection there degrades to the user's original prompt - it
never blocks generation.
"""

from __future__ import annotations

import re

# Phrases that indicate the model refused or deflected instead of enhancing.
REFUSAL_PATTERNS: tuple[str, ...] = (
    "i cannot",
    "i can't",
    "i'm unable",
    "i am unable",
    "i'm not able",
    "i apologize",
    "i'm sorry",
    "i am sorry",
    "as an ai",
    "as a language model",
    "i'm designed to",
    "i must decline",
    "i have to decline",
    "not appropriate",
    "against my guidelines",
    "goes against my",
    "i cannot assist",
    "unable to help with",
)

# Jaccard word-overlap above this means the output is basically the original
# echoed back. Union-based (not retention-based) so a faithful expansion that
# keeps every original word still scores low and passes. Tokens are word
# characters only (punctuation-insensitive), so "original + trailing period"
# is caught even for short prompts.
_ECHO_OVERLAP = 0.85

_WORD_RE = re.compile(r"\w+")


def _contains_refusal(text: str) -> str | None:
    """Return the first refusal pattern found in the text, or None."""
    lowered = text.lower()
    for pattern in REFUSAL_PATTERNS:
        if pattern in lowered:
            return pattern
    return None


def looks_like_refusal(text: str) -> bool:
    """True if the output carries model-refusal boilerplate."""
    return _contains_refusal(text) is not None


def is_near_echo(original: str, enhanced: str) -> bool:
    """True if the enhanced output is basically the original prompt echoed back."""
    if enhanced.strip() == original.strip():
        return True
    orig_words = set(_WORD_RE.findall(original.lower()))
    enhanced_words = set(_WORD_RE.findall(enhanced.lower()))
    if not orig_words or not enhanced_words:
        return False
    overlap = len(orig_words & enhanced_words) / len(orig_words | enhanced_words)
    return overlap > _ECHO_OVERLAP


def validate_positive_output(original: str, enhanced: str | None) -> tuple[str | None, str | None]:
    """Validate an LLM-enhanced positive prompt before it reaches the pipeline.

    Args:
        original: The user's original prompt for this image (the echo baseline).
        enhanced: The raw content the model returned.

    Returns:
        (cleaned_output, None) on success, or (None, reason) on rejection.
        The cleaned output is the stripped enhanced text.
    """
    if not enhanced or not enhanced.strip():
        return None, "empty response"

    pattern = _contains_refusal(enhanced)
    if pattern is not None:
        return None, f"model refusal ({pattern!r})"

    if is_near_echo(original, enhanced):
        return None, "output echoes the original prompt"

    return enhanced.strip(), None