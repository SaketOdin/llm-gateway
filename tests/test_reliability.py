"""Retry policy and circuit breaker state machine."""

from __future__ import annotations

from app.reliability import BreakerState, CircuitBreaker, RetryPolicy


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_backoff_is_exponential_with_full_jitter_and_capped() -> None:
    policy = RetryPolicy(max_attempts=10, base_s=0.1, max_s=1.0)
    assert policy.backoff(0, rng=lambda: 1.0) == 0.1
    assert policy.backoff(2, rng=lambda: 1.0) == 0.4
    assert policy.backoff(10, rng=lambda: 1.0) == 1.0  # capped
    assert policy.backoff(3, rng=lambda: 0.0) == 0.0  # full jitter lower bound
    assert 0.0 <= policy.backoff(3) <= 0.8


def test_retry_after_is_honoured_but_long_waits_fail_over() -> None:
    policy = RetryPolicy(max_attempts=3, base_s=0.1, max_s=1.0, max_retry_after_s=5.0)
    assert policy.delay_for(0, retry_after=2.0, rng=lambda: 1.0) == 2.0
    assert policy.delay_for(0, retry_after=30.0) is None  # too long: go to the next provider
    assert policy.delay_for(2, retry_after=None) is None  # attempts exhausted


def test_breaker_opens_after_threshold_and_rejects() -> None:
    transitions: list[BreakerState] = []
    b = CircuitBreaker("p", failure_threshold=3, cooldown_s=10, clock=FakeClock(),
                       on_transition=lambda _n, s: transitions.append(s))
    for _ in range(2):
        assert b.allow_request()
        b.record_failure()
    assert b.state is BreakerState.CLOSED
    b.record_failure()
    assert b.state is BreakerState.OPEN
    assert not b.allow_request()
    assert transitions == [BreakerState.OPEN]


def test_success_resets_consecutive_failure_count() -> None:
    b = CircuitBreaker("p", failure_threshold=3, clock=FakeClock())
    b.record_failure()
    b.record_failure()
    b.record_success()
    b.record_failure()
    b.record_failure()
    assert b.state is BreakerState.CLOSED


def test_half_open_allows_limited_probes_then_closes_on_success() -> None:
    clock = FakeClock()
    b = CircuitBreaker("p", failure_threshold=1, cooldown_s=10, half_open_max_calls=1, clock=clock)
    b.record_failure()
    assert b.state is BreakerState.OPEN
    clock.now = 10.0
    assert b.state is BreakerState.HALF_OPEN
    assert b.allow_request()  # the single probe
    assert not b.allow_request()  # concurrent requests still rejected
    b.record_success()
    assert b.state is BreakerState.CLOSED
    assert b.allow_request()


def test_half_open_probe_failure_reopens_and_restarts_cooldown() -> None:
    clock = FakeClock()
    b = CircuitBreaker("p", failure_threshold=1, cooldown_s=10, clock=clock)
    b.record_failure()
    clock.now = 10.0
    assert b.allow_request()
    b.record_failure()
    assert b.state is BreakerState.OPEN
    clock.now = 15.0
    assert b.state is BreakerState.OPEN  # cooldown restarted at t=10
    clock.now = 20.0
    assert b.state is BreakerState.HALF_OPEN


def test_release_frees_half_open_slot_without_health_signal() -> None:
    clock = FakeClock()
    b = CircuitBreaker("p", failure_threshold=1, cooldown_s=1, clock=clock)
    b.record_failure()
    clock.now = 1.0
    assert b.allow_request()
    b.release()  # e.g. the probe was a 400: says nothing about provider health
    assert b.allow_request()
