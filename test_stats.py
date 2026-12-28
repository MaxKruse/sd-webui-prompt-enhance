"""Deterministic tests for prompt_enhancer.stats aggregation. Pure stdlib."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prompt_enhancer.client import ChatResult  # noqa: E402
from prompt_enhancer.stats import aggregate_batch  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"  {'PASS' if ok else 'FAIL'}: {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    entries = [
        (0, ChatResult(content="a", completion_tokens=100, prompt_ms=200, predicted_ms=1000, wall_ms=1200)),
        (1, ChatResult(content="b", completion_tokens=50, prompt_ms=100, predicted_ms=500, wall_ms=600)),
        (0, ChatResult(content="c", completion_tokens=200, prompt_ms=400, predicted_ms=2000, wall_ms=2400)),
        (1, ChatResult(error="boom")),
    ]
    stats = aggregate_batch("Test batch", entries, elapsed_ms=3000)
    check("totals", stats.requests == 4 and stats.ok == 3 and stats.failed == 1 and stats.tokens == 350, repr(stats))
    check("decode tps", abs(stats.decode_tps - 350 / 3.5) < 1e-9, repr(stats.decode_tps))
    check("wall throughput", abs(stats.wall_throughput_tps - 350 / 3.0) < 1e-9, repr(stats.wall_throughput_tps))
    check("per-slot aggregation", stats.slots[0].tokens == 300 and stats.slots[1].tokens == 50
          and stats.slots[1].failed == 1, repr(stats.slots))
    check("slot averages", stats.slots[0].avg_predicted_ms == 1500 and stats.slots[0].avg_wall_ms == 1800
          and stats.slots[0].max_wall_ms == 2400, repr(stats.slots[0]))
    rendered = stats.format()
    check("format shows totals and slots", "Test batch" in rendered and "slot" in rendered
          and "350" in rendered and "1.0s" not in rendered, rendered)
    check("empty batch", aggregate_batch("Empty", [], 0).requests == 0
          and aggregate_batch("Empty", [], 0).wall_throughput_tps == 0.0)
    print(f"\n{len(FAILURES)} failure(s)" if FAILURES else "\nAll checks passed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
