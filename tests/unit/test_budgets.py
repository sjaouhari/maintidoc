"""Each request budget is enforced in code and can be forced in a test (brief §9)."""

import pytest

from maintidoc.agent.budgets import BudgetExceededError, RequestBudget
from maintidoc.config import load_settings

SETTINGS = load_settings(environ={}).budgets


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_model_call_budget() -> None:
    budget = RequestBudget.from_settings(SETTINGS)
    for _ in range(SETTINGS.max_model_calls):
        budget.consume_model_call()
    with pytest.raises(BudgetExceededError) as info:
        budget.consume_model_call()
    assert info.value.kind == "model_calls" and budget.model_calls == 6


def test_mcp_call_budget() -> None:
    budget = RequestBudget.from_settings(SETTINGS)
    for _ in range(3):
        budget.consume_mcp_call()
    with pytest.raises(BudgetExceededError, match="mcp_calls"):
        budget.consume_mcp_call()


def test_processing_time_budget() -> None:
    clock = FakeClock()
    budget = RequestBudget.from_settings(SETTINGS, clock)
    clock.now = 59.0
    budget.consume_model_call()
    clock.now = 60.5
    with pytest.raises(BudgetExceededError, match="processing_time"):
        budget.consume_model_call()


def test_human_wait_is_not_counted() -> None:
    clock = FakeClock()
    budget = RequestBudget.from_settings(SETTINGS, clock)
    clock.now = 40.0
    budget.consume_mcp_call()
    saved = budget.snapshot()
    clock.now = 3600.0  # one hour waiting for the approval
    resumed = RequestBudget.restore(SETTINGS, saved, clock)
    assert resumed.elapsed_s() == pytest.approx(40.0)
    assert resumed.mcp_calls == 1
    clock.now = 3625.0
    with pytest.raises(BudgetExceededError, match="processing_time"):
        resumed.consume_mcp_call()
