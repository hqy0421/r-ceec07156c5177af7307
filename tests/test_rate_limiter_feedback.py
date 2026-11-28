"""Tests for rate-limit reconciliation, server feedback and charged retries."""

from __future__ import annotations

import time
from typing import Any, Optional

import pytest

from pyresilience import (
    RateLimit,
    RateLimiterConfig,
    RateLimitFeedback,
    RateLimitWindow,
)
from pyresilience._limiter_core import _LimiterCore
from pyresilience._weighted_limiter import (
    _AsyncWeightedRateLimiter,
    _WeightedRateLimiter,
)

# A long period keeps refill negligible, so levels are deterministic.
LONG = 3600.0


class TestReconcileAndFeedbackSync:
    def test_actual_cost_gives_back_the_unused_estimate(self) -> None:
        config = RateLimiterConfig(
            max_calls=10,
            period=LONG,
            limits=[
                RateLimit(
                    100, LONG, name="tokens", cost=lambda: 50, actual_cost=lambda result: result
                )
            ],
        )
        limiter = _WeightedRateLimiter(config)
        assert limiter.observes is True
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        assert limiter.bind(lambda: 20, costs)() == 20
        assert limiter.levels()["tokens"] == pytest.approx(80.0, abs=0.1)

    def test_actual_cost_above_estimate_creates_debt(self) -> None:
        config = RateLimiterConfig(
            max_calls=10,
            period=LONG,
            limits=[
                RateLimit(
                    100, LONG, name="tokens", cost=lambda: 10, actual_cost=lambda result: result
                )
            ],
        )
        limiter = _WeightedRateLimiter(config)
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        limiter.bind(lambda: 150, costs)()
        assert limiter.levels()["tokens"] < 0
        costs, blocker = limiter.reserve((), {})
        assert costs is None
        assert blocker == "tokens"

    def test_actual_cost_on_primary_limit(self) -> None:
        limiter = _WeightedRateLimiter(
            RateLimiterConfig(
                max_calls=10, period=LONG, cost=lambda: 5, actual_cost=lambda result: 2
            )
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        limiter.bind(lambda: "ok", costs)()
        assert limiter.levels()["calls"] == pytest.approx(8.0, abs=0.01)

    def test_actual_cost_none_keeps_the_estimate(self) -> None:
        limiter = _WeightedRateLimiter(
            RateLimiterConfig(
                max_calls=10, period=LONG, cost=lambda: 5, actual_cost=lambda result: None
            )
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        limiter.bind(lambda: "ok", costs)()
        assert limiter.levels()["calls"] == pytest.approx(5.0, abs=0.01)

    def test_actual_cost_error_never_breaks_the_call(self) -> None:
        def broken(result: Any) -> float:
            raise RuntimeError("bad usage parser")

        limiter = _WeightedRateLimiter(
            RateLimiterConfig(max_calls=10, period=LONG, cost=lambda: 5, actual_cost=broken)
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        assert limiter.bind(lambda: "ok", costs)() == "ok"
        assert limiter.levels()["calls"] == pytest.approx(5.0, abs=0.01)

    def test_failed_call_keeps_the_estimate_charged(self) -> None:
        limiter = _WeightedRateLimiter(
            RateLimiterConfig(
                max_calls=10, period=LONG, cost=lambda: 5, actual_cost=lambda result: 0
            )
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None

        def boom() -> None:
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            limiter.bind(boom, costs)()
        assert limiter.levels()["calls"] == pytest.approx(5.0, abs=0.01)

    def test_feedback_retry_after_pauses_then_resumes(self) -> None:
        limiter = _WeightedRateLimiter(
            RateLimiterConfig(
                max_calls=10,
                period=LONG,
                feedback=lambda outcome: RateLimitFeedback(retry_after=0.3),
            )
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        limiter.bind(lambda: "ok", costs)()

        costs, blocker = limiter.reserve((), {})
        assert costs is None
        assert blocker == "server feedback"
        assert limiter._core.paused_for() > 0

        time.sleep(0.4)
        assert limiter._core.paused_for() == 0.0
        assert limiter.acquire() is True

    def test_feedback_pause_is_waited_out_within_max_wait(self) -> None:
        limiter = _WeightedRateLimiter(
            RateLimiterConfig(
                max_calls=10,
                period=LONG,
                max_wait=2.0,
                feedback=lambda outcome: RateLimitFeedback(retry_after=0.2),
            )
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        limiter.bind(lambda: "ok", costs)()
        start = time.monotonic()
        assert limiter.acquire() is True
        assert time.monotonic() - start >= 0.1

    def test_feedback_remaining_lowers_but_never_raises_a_level(self) -> None:
        answers = [
            RateLimitFeedback(remaining={"calls": 2}),
            RateLimitFeedback(remaining={"calls": 9, "unknown": 1}),
        ]
        limiter = _WeightedRateLimiter(
            RateLimiterConfig(max_calls=10, period=LONG, feedback=lambda outcome: answers.pop(0))
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        limiter.bind(lambda: "ok", costs)()
        assert limiter.levels()["calls"] == pytest.approx(2.0, abs=0.01)

        costs, _ = limiter.reserve((), {})
        assert costs is not None
        limiter.bind(lambda: "ok", costs)()
        assert limiter.levels()["calls"] == pytest.approx(1.0, abs=0.01)

    def test_feedback_sees_the_raised_exception(self) -> None:
        seen: list[Any] = []

        def feedback(outcome: Any) -> Optional[RateLimitFeedback]:
            seen.append(outcome)
            return RateLimitFeedback(retry_after=30.0)

        limiter = _WeightedRateLimiter(
            RateLimiterConfig(max_calls=10, period=LONG, feedback=feedback)
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None

        def boom() -> None:
            raise ValueError("429")

        with pytest.raises(ValueError):
            limiter.bind(boom, costs)()
        assert isinstance(seen[0], ValueError)
        assert limiter.acquire() is False

    def test_feedback_error_never_breaks_the_call(self) -> None:
        def broken(outcome: Any) -> RateLimitFeedback:
            raise RuntimeError("bad header parser")

        limiter = _WeightedRateLimiter(
            RateLimiterConfig(max_calls=10, period=LONG, feedback=broken)
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        assert limiter.bind(lambda: "ok", costs)() == "ok"
        assert limiter.acquire() is True

    def test_feedback_none_changes_nothing(self) -> None:
        limiter = _WeightedRateLimiter(
            RateLimiterConfig(max_calls=10, period=LONG, feedback=lambda outcome: None)
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        limiter.bind(lambda: "ok", costs)()
        assert limiter.levels()["calls"] == pytest.approx(9.0, abs=0.01)

    def test_charge_retries_debits_every_attempt(self) -> None:
        limiter = _WeightedRateLimiter(
            RateLimiterConfig(max_calls=10, period=LONG, charge_retries=True)
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        bound = limiter.bind(lambda: "ok", costs)
        bound()
        bound()
        bound()
        assert limiter.levels()["calls"] == pytest.approx(7.0, abs=0.01)

    def test_retries_are_free_without_charge_retries(self) -> None:
        limiter = _WeightedRateLimiter(
            RateLimiterConfig(max_calls=10, period=LONG, feedback=lambda outcome: None)
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        bound = limiter.bind(lambda: "ok", costs)
        bound()
        bound()
        assert limiter.levels()["calls"] == pytest.approx(9.0, abs=0.01)

    def test_uncharged_retry_is_debited_its_actual_cost(self) -> None:
        limiter = _WeightedRateLimiter(
            RateLimiterConfig(
                max_calls=100, period=LONG, cost=lambda: 10, actual_cost=lambda result: 10
            )
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        bound = limiter.bind(lambda: "ok", costs)
        bound()
        assert limiter.levels()["calls"] == pytest.approx(90.0, abs=0.1)
        bound()  # a retry: nothing was reserved for it, so its real usage is debited
        assert limiter.levels()["calls"] == pytest.approx(80.0, abs=0.1)


def _window(
    reset_in: float, remaining: Optional[float], retry_after: Optional[float] = None
) -> RateLimitWindow:
    return RateLimitWindow(
        reset=time.time() + reset_in,
        remaining=remaining,
        retry_after=retry_after,
    )


def _mono() -> float:
    return time.monotonic()


def _wall() -> float:
    return time.time()


class TestWindowAttributionSync:
    """Window-attributed feedback must not let an ended window govern a new one."""

    def _core(self) -> _LimiterCore:
        return _LimiterCore(RateLimiterConfig(max_calls=10, period=60.0))

    def test_stale_window_cannot_lower_a_new_window_level(self) -> None:
        core = self._core()
        # The old window is exhausted; the limiter follows the report
        fb_old = RateLimitFeedback(windows={"calls": _window(0.2, 0.0)})
        with core._lock:
            core._apply_feedback(fb_old, _mono(), _wall())
        assert core.levels()["calls"] == pytest.approx(0.0, abs=0.01)

        # The new window reports 8 left; the quota renews and the report applies
        fb_new = RateLimitFeedback(windows={"calls": _window(55.0, 8.0)})
        with core._lock:
            core._apply_feedback(fb_new, _mono(), _wall())
        assert core.levels()["calls"] == pytest.approx(8.0, abs=0.01)

        # A late response from the already-ended previous window reports 0
        fb_stale = RateLimitFeedback(
            windows={"calls": RateLimitWindow(reset=_wall() - 1.0, remaining=0.0)}
        )
        with core._lock:
            core._apply_feedback(fb_stale, _mono(), _wall())
        # The new window's level is untouched
        assert core.levels()["calls"] == pytest.approx(8.0, abs=0.01)

    def test_stale_window_cannot_extend_a_new_window_pause(self) -> None:
        core = self._core()
        fb_new = RateLimitFeedback(windows={"calls": _window(30.0, 0.0, retry_after=30.0)})
        with core._lock:
            core._apply_feedback(fb_new, _mono(), _wall())
        assert core.paused_for() == pytest.approx(30.0, abs=0.5)

        # New window arrives: reports a healthy level and a far reset, no pause
        fb_fresh = RateLimitFeedback(windows={"calls": _window(90.0, 9.0)})
        with core._lock:
            core._apply_feedback(fb_fresh, _mono(), _wall())
        assert core.paused_for() == 0.0

        # The old window's late zero-remaining response must not bring the pause back
        fb_old = RateLimitFeedback(
            windows={"calls": RateLimitWindow(reset=_wall() - 0.5, remaining=0.0, retry_after=60.0)}
        )
        with core._lock:
            core._apply_feedback(fb_old, _mono(), _wall())
        assert core.paused_for() == 0.0
        assert core.levels()["calls"] == pytest.approx(9.0, abs=0.01)

    def test_current_window_feedback_takes_effect_immediately(self) -> None:
        core = self._core()
        first = RateLimitFeedback(windows={"calls": _window(40.0, 9.0)})
        with core._lock:
            core._apply_feedback(first, _mono(), _wall())
        # A later, trusted report for the same still-open window is more conservative
        second = RateLimitFeedback(windows={"calls": _window(40.0, 2.0)})
        with core._lock:
            core._apply_feedback(second, _mono(), _wall())
        assert core.levels()["calls"] == pytest.approx(2.0, abs=0.01)

    def test_same_window_reports_merge_on_lowest_level_and_longest_pause(self) -> None:
        core = self._core()
        with core._lock:
            core._apply_feedback(
                RateLimitFeedback(windows={"calls": _window(40.0, 5.0, retry_after=5.0)}),
                _mono(),
                _wall(),
            )
            core._apply_feedback(
                RateLimitFeedback(windows={"calls": _window(40.0, 7.0, retry_after=12.0)}),
                _mono(),
                _wall(),
            )
        # min(5, 7) and max(5, 12)
        assert core.levels()["calls"] == pytest.approx(5.0, abs=0.01)
        assert core.paused_for() == pytest.approx(12.0, abs=0.5)

    def test_same_window_report_never_raises_a_level(self) -> None:
        core = self._core()
        with core._lock:
            core._apply_feedback(
                RateLimitFeedback(windows={"calls": _window(40.0, 3.0)}), _mono(), _wall()
            )
            core._apply_feedback(
                RateLimitFeedback(windows={"calls": _window(40.0, 9.0)}), _mono(), _wall()
            )
        assert core.levels()["calls"] == pytest.approx(3.0, abs=0.01)

    def test_same_window_with_small_reset_drift_is_not_treated_as_stale(self) -> None:
        core = self._core()
        reset = _wall() + 40.0
        with core._lock:
            core._apply_feedback(
                RateLimitFeedback(windows={"calls": RateLimitWindow(reset=reset, remaining=5.0)}),
                _mono(),
                _wall(),
            )
            # A second response of the same window carries a slightly older epoch
            core._apply_feedback(
                RateLimitFeedback(
                    windows={"calls": RateLimitWindow(reset=reset - 0.2, remaining=2.0)}
                ),
                _mono(),
                _wall(),
            )
        assert core.levels()["calls"] == pytest.approx(2.0, abs=0.01)

    def test_report_for_unknown_limit_is_ignored(self) -> None:
        core = self._core()
        fb = RateLimitFeedback(windows={"unknown": _window(40.0, 0.0)})
        with core._lock:
            core._apply_feedback(fb, _mono(), _wall())
        assert core.levels()["calls"] == pytest.approx(10.0, abs=0.01)
        assert core.paused_for() == 0.0

    def test_windowed_report_shadows_its_plain_remaining_duplicate(self) -> None:
        core = self._core()
        # The same response carries both shapes; the stale plain value must not win
        fb = RateLimitFeedback(
            remaining={"calls": 0.0},
            windows={"calls": _window(50.0, 8.0)},
        )
        with core._lock:
            core._apply_feedback(fb, _mono(), _wall())
        assert core.levels()["calls"] == pytest.approx(8.0, abs=0.01)

    def test_unattributed_feedback_keeps_the_conservative_rules(self) -> None:
        core = self._core()
        with core._lock:
            # Lower only
            core._apply_feedback(RateLimitFeedback(remaining={"calls": 4.0}), _mono(), _wall())
            core._apply_feedback(RateLimitFeedback(remaining={"calls": 9.0}), _mono(), _wall())
        assert core.levels()["calls"] == pytest.approx(4.0, abs=0.01)
        # Pause extends only; it has no window identity, so it cannot be retracted
        with core._lock:
            core._apply_feedback(RateLimitFeedback(retry_after=3.0), _mono(), _wall())
        assert core.paused_for() == pytest.approx(3.0, abs=0.5)

    def test_reset_clears_window_identity_and_pauses(self) -> None:
        core = self._core()
        with core._lock:
            core._apply_feedback(
                RateLimitFeedback(windows={"calls": _window(40.0, 0.0, retry_after=40.0)}),
                _mono(),
                _wall(),
            )
        assert core.paused_for() > 0
        core.reset()
        assert core.paused_for() == 0.0
        assert core.levels()["calls"] == pytest.approx(10.0, abs=0.01)
        bucket = core.buckets[0]
        assert bucket.window_end == 0.0
        assert bucket.window_ttl == 0.0
        assert bucket.pause_until == 0.0

    def test_end_to_end_stale_response_does_not_pause_the_new_window(self) -> None:
        # Responses arrive out of order: the new-window response lands first, the
        # old-window response (with its balance and reset) only afterwards
        fresh = RateLimitFeedback(windows={"calls": _window(30.0, 8.0)})
        stale = RateLimitFeedback(
            windows={"calls": RateLimitWindow(reset=_wall() - 0.1, remaining=0.0, retry_after=30.0)}
        )
        limiter = _WeightedRateLimiter(
            RateLimiterConfig(max_calls=10, period=60.0, feedback=lambda outcome: fresh)
        )
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        limiter.bind(lambda: "new-window", costs)()
        assert limiter.levels()["calls"] == pytest.approx(8.0, abs=0.01)

        # The late old-window response must change nothing
        limiter._core.feedback = lambda outcome: stale
        costs, _ = limiter.reserve((), {})
        assert costs is not None
        limiter.bind(lambda: "old-window-late", costs)()
        assert limiter._core.paused_for() == 0.0
        assert limiter.levels()["calls"] == pytest.approx(7.0, abs=0.01)
        assert limiter.acquire() is True


class TestWindowAttributionAsync:
    async def test_async_twin_applies_window_attribution(self) -> None:
        fresh = RateLimitFeedback(windows={"calls": _window(30.0, 8.0)})
        stale = RateLimitFeedback(
            windows={"calls": RateLimitWindow(reset=_wall() - 0.1, remaining=0.0, retry_after=30.0)}
        )
        limiter = _AsyncWeightedRateLimiter(
            RateLimiterConfig(max_calls=10, period=60.0, feedback=lambda outcome: fresh)
        )
        costs, _ = await limiter.reserve((), {})
        assert costs is not None

        async def call() -> str:
            return "ok"

        await limiter.bind(call, costs)()
        assert limiter.levels()["calls"] == pytest.approx(8.0, abs=0.01)

        # The late old-window response neither pauses nor empties the new window
        limiter._core.feedback = lambda outcome: stale
        costs, _ = await limiter.reserve((), {})
        assert costs is not None
        await limiter.bind(call, costs)()
        assert limiter._core.paused_for() == 0.0
        assert limiter.levels()["calls"] == pytest.approx(7.0, abs=0.01)
        assert await limiter.acquire() is True
