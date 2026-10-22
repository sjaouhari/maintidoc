"""Per-request budgets enforced in code (brief §9): MCP calls, model calls, processing time.

The human wait is excluded: when the graph stops for approval, the budget is saved with
`snapshot()` and rebuilt with `restore()` when the user answers.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from maintidoc.config import BudgetSettings

BudgetKind = Literal["mcp_calls", "model_calls", "processing_time"]


class BudgetExceededError(Exception):
    def __init__(self, kind: BudgetKind, limit: float) -> None:
        super().__init__(f"budget exceeded: {kind} (limit {limit})")
        self.kind, self.limit = kind, limit


@dataclass
class RequestBudget:
    max_mcp_calls: int
    max_model_calls: int
    max_processing_s: float
    clock: Callable[[], float] = time.monotonic
    mcp_calls: int = 0
    model_calls: int = 0
    elapsed_before_s: float = 0.0  # processing time of earlier runs of the same request
    started: float = field(init=False)

    def __post_init__(self) -> None:
        self.started = self.clock()

    @classmethod
    def from_settings(
        cls, settings: BudgetSettings, clock: Callable[[], float] = time.monotonic
    ) -> RequestBudget:
        return cls(
            settings.max_mcp_calls, settings.max_model_calls, settings.max_processing_s, clock
        )

    def elapsed_s(self) -> float:
        return self.elapsed_before_s + self.clock() - self.started

    def check_time(self) -> None:
        if self.elapsed_s() > self.max_processing_s:
            raise BudgetExceededError("processing_time", self.max_processing_s)

    def consume_model_call(self) -> None:
        """Call before each model call: refuses the call that would exceed the budget."""
        self.check_time()
        if self.model_calls >= self.max_model_calls:
            raise BudgetExceededError("model_calls", self.max_model_calls)
        self.model_calls += 1

    def consume_mcp_call(self) -> None:
        self.check_time()
        if self.mcp_calls >= self.max_mcp_calls:
            raise BudgetExceededError("mcp_calls", self.max_mcp_calls)
        self.mcp_calls += 1

    def snapshot(self) -> dict[str, float]:
        """State to keep in the graph checkpoint while waiting for the human."""
        return {
            "mcp_calls": self.mcp_calls,
            "model_calls": self.model_calls,
            "elapsed_s": self.elapsed_s(),
        }

    @classmethod
    def restore(
        cls,
        settings: BudgetSettings,
        state: dict[str, float],
        clock: Callable[[], float] = time.monotonic,
    ) -> RequestBudget:
        budget = cls.from_settings(settings, clock)
        budget.mcp_calls, budget.model_calls = int(state["mcp_calls"]), int(state["model_calls"])
        budget.elapsed_before_s = float(state["elapsed_s"])
        return budget
