"""Hard execution limits and tool retry helpers (FR-07, NFR-01, NFR-02)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypeVar

from config import settings

T = TypeVar("T")


class BudgetExceededError(RuntimeError):
    """Raised cleanly when a run exceeds retry, tool-call, token, or time limits."""

    def __init__(self, reason: str, kind: str) -> None:
        super().__init__(reason)
        self.kind = kind


@dataclass
class RunBudget:
    """Tracks per-run execution limits so no workflow can loop indefinitely."""

    max_retries: int = settings.MAX_VERIFY_RETRIES
    max_tool_calls: int = settings.MAX_TOOL_CALLS
    max_tokens: int = settings.MAX_TOKENS_PER_RUN
    max_duration_s: float = settings.MAX_DURATION_S
    start_time: float = field(default_factory=time.perf_counter)

    tool_calls: int = 0
    tokens_used: int = 0
    retries_used: int = 0

    def elapsed_s(self) -> float:
        return time.perf_counter() - self.start_time

    def check_time(self) -> None:
        elapsed = self.elapsed_s()
        if elapsed > self.max_duration_s:
            raise BudgetExceededError(
                f"Run exceeded hard time limit ({elapsed:.2f}s > {self.max_duration_s:.2f}s)",
                kind="time",
            )

    def record_tool_call(self, count: int = 1) -> None:
        self.check_time()
        self.tool_calls += count
        if self.tool_calls > self.max_tool_calls:
            raise BudgetExceededError(
                f"Run exceeded tool-call limit ({self.tool_calls} > {self.max_tool_calls})",
                kind="tool_calls",
            )

    def record_tokens(self, tokens: int) -> None:
        self.check_time()
        self.tokens_used += max(0, int(tokens))
        if self.tokens_used > self.max_tokens:
            raise BudgetExceededError(
                f"Run exceeded token limit ({self.tokens_used} > {self.max_tokens})",
                kind="tokens",
            )

    def record_retry(self) -> None:
        self.check_time()
        self.retries_used += 1
        if self.retries_used > self.max_retries:
            raise BudgetExceededError(
                f"Run exceeded retry limit ({self.retries_used} > {self.max_retries})",
                kind="retries",
            )

    def snapshot(self) -> dict[str, Any]:
        return {
            "tool_calls": self.tool_calls,
            "max_tool_calls": self.max_tool_calls,
            "tokens_used": self.tokens_used,
            "max_tokens": self.max_tokens,
            "retries_used": self.retries_used,
            "max_retries": self.max_retries,
            "elapsed_s": round(self.elapsed_s(), 3),
            "max_duration_s": self.max_duration_s,
        }


def retry_tool(
    fn: Callable[[], T],
    max_retries: int = settings.TOOL_MAX_RETRIES,
    base_delay_s: float = 0.05,
    sleep_fn: Callable[[float], None] = time.sleep,
    budget: Optional[RunBudget] = None,
) -> T:
    """Execute a tool callable, retrying up to `max_retries` times (default 2 -> 3 attempts)."""
    last_exc: Optional[BaseException] = None
    for attempt in range(max_retries + 1):
        if budget is not None:
            budget.record_tool_call()
        try:
            return fn()
        except BudgetExceededError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                delay = base_delay_s * (2 ** attempt)
                if delay > 0:
                    sleep_fn(delay)
    assert last_exc is not None
    raise last_exc
