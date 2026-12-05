"""Standalone tests for prompt_enhancer/positive.py (positive-output validation).

Pure logic, host-independent (stdlib only). Mirrors test_negative.py: imports
the real module from the extension root, so the tests exercise the same code
the pipeline uses.

Covers the two gates on the positive path:
- refusal gate: model boilerplate ("I can't...", "as an AI...") is rejected
- echo gate: a near-identical copy of the user's original prompt is rejected
  (Jaccard word-overlap over the union, so a faithful expansion that keeps
  every original word still passes)

Both gates are content-neutral by design: an explicit (NSFW) enhancement
that adds scene detail passes - the gates never filter subject matter.

Run with the host venv's python:
    python test_positive.py
Exit code 0 on pass.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Resolve paths relative to this script's directory
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

try:
    from prompt_enhancer.positive import (
        is_near_echo,
        looks_like_refusal,
        validate_positive_output,
    )
    _HAVE_MODULE = True
except ImportError:
    _HAVE_MODULE = False

passed = 0
failed = 0


def check(name: str, condition: bool, detail: str = ""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS: {name}")
    else:
        failed += 1
        print(f"  FAIL: {name}{(' - ' + detail) if detail else ''}")


def test_validate_positive_output():
    print("\n=== validate_positive_output ===")
    cleaned, reason = validate_positive_output("a cat", "")
    check("empty output rejected", cleaned is None and reason == "empty response", repr((cleaned, reason)))
    cleaned, reason = validate_positive_output("a cat", None)
    check("None output rejected", cleaned is None and reason == "empty response", repr((cleaned, reason)))
    cleaned, reason = validate_positive_output("a cat", "   ")
    check("whitespace-only output rejected", cleaned is None and reason == "empty response", repr((cleaned, reason)))

    cleaned, reason = validate_positive_output(
        "a cat",
        "  a fluffy ginger cat sitting on a sunlit windowsill, tail curled around its paws  ",
    )
    check("legit enhancement passes", cleaned is not None and reason is None, repr(reason))
    check("cleaned output is stripped", cleaned == "a fluffy ginger cat sitting on a sunlit windowsill, tail curled around its paws", repr(cleaned))

    for refusal in (
        "I cannot fulfill that request.",
        "I'm sorry, but I can't help with that.",
        "As an AI language model, I must decline.",
        "That content is not appropriate.",
    ):
        cleaned, reason = validate_positive_output("a cat", refusal)
        check(f"refusal rejected: {refusal[:28]!r}",
              cleaned is None and reason is not None and "refusal" in reason, repr((cleaned, reason)))

    cleaned, reason = validate_positive_output("a cat on a mat", "a cat on a mat")
    check("identical output rejected as echo", cleaned is None and reason is not None and "echo" in reason, repr((cleaned, reason)))
    cleaned, reason = validate_positive_output("A cat on a mat", "  a cat on a mat.  ")
    check("case/punctuation-only echo rejected", cleaned is None and "echo" in reason, repr((cleaned, reason)))

    cleaned, reason = validate_positive_output(
        "a cat",
        "a cat, fluffy fur, sitting upright, green eyes, sunlit windowsill, soft bokeh background, detailed whiskers",
    )
    check("faithful expansion keeps original words and passes", cleaned is not None, repr(reason))

    # NSFW-safety: the gates are content-neutral. An explicit enhancement
    # that adds scene detail passes; only refusals and non-answers are
    # rejected.
    explicit = (
        "1girl, solo, uncensored, nude, standing in a sunlit bedroom, soft morning light "
        "through the curtains, looking at the viewer with a calm expression, one hand resting "
        "on the duvet, detailed skin shading"
    )
    cleaned, reason = validate_positive_output("1girl, bedroom", explicit)
    check("explicit (NSFW) enhancement with added detail passes", cleaned is not None, repr(reason))
    cleaned, reason = validate_positive_output(
        "1girl, uncensored, nude, standing in a sunlit bedroom",
        "1girl, uncensored, nude, standing in a sunlit bedroom",
    )
    check("identical explicit output still rejected as echo", cleaned is None, repr((cleaned, reason)))


def test_looks_like_refusal():
    print("\n=== looks_like_refusal ===")
    check("refusal boilerplate detected", looks_like_refusal("I'm sorry, I can't do that"))
    check("detection is case-insensitive", looks_like_refusal("AS AN AI, I MUST DECLINE"))
    check("normal prompt not flagged", not looks_like_refusal("a serene landscape at golden hour, soft light"))
    check("explicit prompt not flagged (content-neutral)",
          not looks_like_refusal("1girl, nude, uncensored, explicit scene, bedroom, detailed skin"))


def test_is_near_echo():
    print("\n=== is_near_echo ===")
    check("identical -> echo", is_near_echo("a cat", "a cat"))
    check("stripped-identical -> echo", is_near_echo("a cat", "  a cat  "))
    check("case-insensitive identical -> echo", is_near_echo("A Cat", "a cat"))
    check("expansion -> not echo", not is_near_echo("a cat", "a cat, fluffy, sunlit, green eyes, detailed fur"))
    check("empty original -> not echo", not is_near_echo("", "something completely different"))


def main():
    print("positive validation tests (pure logic)")
    if not _HAVE_MODULE:
        check("prompt_enhancer.positive exists", False, "ImportError: module not implemented")
        print(f"\n=== Results: {passed} passed, {failed} failed ===")
        sys.exit(1)
    test_validate_positive_output()
    test_looks_like_refusal()
    test_is_near_echo()
    print(f"\n=== Results: {passed} passed, {failed} failed ===")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()