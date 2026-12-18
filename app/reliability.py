"""Retry policy (exponential backoff + full jitter) and a per-provider circuit breaker.

Circuit breaker state machine::

    CLOSED --(N consecutive failures)--> OPEN --(cooldown elapsed)--> HALF_OPEN
    HALF_OPEN --(probe succeeds)--> CLOSED
    HALF_OPEN --(probe fails)-----> OPEN (cooldown restarts)

Breaker state is deliberately *per replica* (in-process), not shared in Redis: each
replica observes provider health from its own traffic, decisions need no network hop
on the hot path, and a few extra probe requests across replicas are harmless. See
docs/ARCHITECTURE.md for the trade-off.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 2  # per provider, including the first attempt
    base_s: float = 0.1
    max_s: float = 2.0
    max_retry_after_s: float = 5.0

    def backoff(self, attempt: int, rng: Callable[[], float] = random.random) -> float:
        """Full-jitter backoff: uniform(0, min(cap, base * 2**attempt)).

        Full jitter (vs. equal or no jitter) spreads retries from many clients evenly,
        which avoids synchronized retry storms against a recovering provider.
        """
        return rng() * min(self.max_s, self.base_s * (2**attempt))

    def delay_for(
        self, attempt: int, retry_after: float | None, rng: Callable[[], float] = random.random
    ) -> float | None:
        """Seconds to wait before retrying the *same* provider, or None to fail over now.

        A Retry-After longer than ``max_retry_after_s`` means the provider is
        shedding load for a while; moving to the next provider beats waiting.
        """
        if attempt + 1 >= self.max_attempts:
            return None
        if retry_after is not None:
            if retry_after > self.max_retry_after_s:
                return None
            return max(retry_after, self.backoff(attempt, rng))
        return self.backoff(attempt, rng)


class BreakerState(Enum):
    CLOSED = 0
    HALF_OPEN = 1
    OPEN = 2


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        cooldown_s: float = 10.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
        on_transition: Callable[[str, BreakerState], None] | None = None,
    ) -> None:
        self.name = name
        self._threshold = failure_threshold
        self._cooldown = cooldown_s
        self._half_open_max = half_open_max_calls
        self._clock = clock
        self._on_transition = on_transition
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._half_open_in_flight = 0

    @property
    def state(self) -> BreakerState:
        # Lazily move OPEN -> HALF_OPEN once the cooldown has elapsed.
        if self._state is BreakerState.OPEN and self._clock() - self._opened_at >= self._cooldown:
            self._transition(BreakerState.HALF_OPEN)
        return self._state

    def allow_request(self) -> bool:
        state = self.state
        if state is BreakerState.CLOSED:
            return True
        if state is BreakerState.HALF_OPEN and self._half_open_in_flight < self._half_open_max:
            self._half_open_in_flight += 1
            return True
        return False

    def record_success(self) -> None:
        self._failures = 0
        if self._state is not BreakerState.CLOSED:
            self._transition(BreakerState.CLOSED)

    def record_failure(self) -> None:
        if self._state is BreakerState.HALF_OPEN:
            self._trip()
            return
        self._failures += 1
        if self._state is BreakerState.CLOSED and self._failures >= self._threshold:
            self._trip()

    def release(self) -> None:
        """Call when an admitted request ended without a health signal (e.g. a 400)."""
        if self._state is BreakerState.HALF_OPEN and self._half_open_in_flight > 0:
            self._half_open_in_flight -= 1

    def _trip(self) -> None:
        self._opened_at = self._clock()
        self._transition(BreakerState.OPEN)

    def _transition(self, new: BreakerState) -> None:
        if new is self._state:
            return
        self._state = new
        self._half_open_in_flight = 0
        if new is BreakerState.CLOSED:
            self._failures = 0
        if self._on_transition:
            self._on_transition(self.name, new)
