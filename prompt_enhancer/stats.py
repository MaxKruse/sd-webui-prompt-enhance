"""Throughput and per-slot timing aggregation for batch enhancement.

Pure aggregation over ChatResult timings - no I/O, no host imports.
"Slot" is the request's position within its bucket (0-based): requests
are dispatched concurrently in bucket order, so position identifies
which parallel slot served the request, even though the server does
not report slot ids in chat responses.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SlotStats:
    slot: int
    requests: int = 0
    ok: int = 0
    failed: int = 0
    tokens: int = 0
    prompt_ms: float = 0.0
    predicted_ms: float = 0.0
    wall_ms: float = 0.0
    max_wall_ms: float = 0.0

    def add(self, result) -> None:
        self.requests += 1
        if result.content:
            self.ok += 1
            self.tokens += result.completion_tokens
            self.prompt_ms += result.prompt_ms
            self.predicted_ms += result.predicted_ms
        else:
            self.failed += 1
        self.wall_ms += result.wall_ms
        self.max_wall_ms = max(self.max_wall_ms, result.wall_ms)

    @property
    def avg_prompt_ms(self) -> float:
        return self.prompt_ms / self.ok if self.ok else 0.0

    @property
    def avg_predicted_ms(self) -> float:
        return self.predicted_ms / self.ok if self.ok else 0.0

    @property
    def avg_wall_ms(self) -> float:
        return self.wall_ms / self.requests if self.requests else 0.0

    @property
    def tps(self) -> float:
        return self.tokens / (self.predicted_ms / 1000) if self.predicted_ms > 0 else 0.0


@dataclass
class BatchStats:
    label: str
    elapsed_ms: float
    slots: dict[int, SlotStats] = field(default_factory=dict)

    @property
    def requests(self) -> int:
        return sum(s.requests for s in self.slots.values())

    @property
    def ok(self) -> int:
        return sum(s.ok for s in self.slots.values())

    @property
    def failed(self) -> int:
        return sum(s.failed for s in self.slots.values())

    @property
    def tokens(self) -> int:
        return sum(s.tokens for s in self.slots.values())

    @property
    def prompt_ms(self) -> float:
        return sum(s.prompt_ms for s in self.slots.values())

    @property
    def predicted_ms(self) -> float:
        return sum(s.predicted_ms for s in self.slots.values())

    @property
    def wall_throughput_tps(self) -> float:
        return self.tokens / (self.elapsed_ms / 1000) if self.elapsed_ms > 0 else 0.0

    @property
    def decode_tps(self) -> float:
        return self.tokens / (self.predicted_ms / 1000) if self.predicted_ms > 0 else 0.0

    def format(self) -> str:
        """One summary block: totals, then one line per slot."""
        lines = [
            f"  {self.label}: {self.ok}/{self.requests} ok, {self.failed} failed, "
            f"{self.tokens} tokens in {self.elapsed_ms / 1000:.1f}s "
            f"({self.wall_throughput_tps:.1f} tok/s wall, {self.decode_tps:.1f} tok/s decode, "
            f"prompt {self.prompt_ms / 1000:.1f}s, decode {self.predicted_ms / 1000:.1f}s)",
            "  slot  n   ok  fail  tokens  avg_prompt  avg_decode  avg_wall  max_wall  tok/s",
        ]
        for slot in sorted(self.slots):
            s = self.slots[slot]
            lines.append(
                f"  {slot:>4}  {s.requests:<3} {s.ok:<3} {s.failed:<4} {s.tokens:<7} "
                f"{s.avg_prompt_ms:>9.0f}ms {s.avg_predicted_ms:>10.0f}ms "
                f"{s.avg_wall_ms:>9.0f}ms {s.max_wall_ms:>8.0f}ms {s.tps:>7.1f}"
            )
        return "\n".join(lines)


def aggregate_batch(label: str, entries: list[tuple[int, object]], elapsed_ms: float) -> BatchStats:
    """Aggregate (slot, ChatResult) entries into a BatchStats."""
    stats = BatchStats(label=label, elapsed_ms=elapsed_ms)
    for slot, result in entries:
        stats.slots.setdefault(slot, SlotStats(slot=slot)).add(result)
    return stats
