"""Unit tests for backend.core.ratelimit.RateLimiter, independent of the login endpoint that uses
it (tests/test_api.py covers that integration)."""
import pytest

from backend.core.ratelimit import RateLimiter


def test_allows_attempts_up_to_the_limit():
    limiter = RateLimiter(max_attempts=3, window_seconds=60)
    assert limiter.check("a", now=0.0) is None
    assert limiter.check("a", now=1.0) is None
    assert limiter.check("a", now=2.0) is None


def test_blocks_once_the_limit_is_hit_within_the_window():
    limiter = RateLimiter(max_attempts=2, window_seconds=60)
    limiter.check("a", now=0.0)
    limiter.check("a", now=1.0)
    retry_after = limiter.check("a", now=2.0)
    assert retry_after is not None and retry_after > 0


def test_retry_after_counts_down_to_when_the_oldest_attempt_expires():
    limiter = RateLimiter(max_attempts=1, window_seconds=10)
    limiter.check("a", now=0.0)
    retry_after = limiter.check("a", now=4.0)
    assert retry_after == pytest.approx(6.0)


def test_a_blocked_attempt_is_not_itself_recorded():
    """Being rejected shouldn't push back the window further -- otherwise a caller that keeps
    hammering the endpoint while blocked would never recover."""
    limiter = RateLimiter(max_attempts=1, window_seconds=10)
    limiter.check("a", now=0.0)
    limiter.check("a", now=1.0)  # blocked, must not count
    limiter.check("a", now=2.0)  # also blocked, must not count
    assert limiter.check("a", now=10.0) is None  # the original attempt (t=0) has now expired


def test_old_attempts_outside_the_window_are_forgotten():
    limiter = RateLimiter(max_attempts=1, window_seconds=10)
    limiter.check("a", now=0.0)
    assert limiter.check("a", now=5.0) is not None  # still inside the window
    assert limiter.check("a", now=10.1) is None  # window has fully elapsed


def test_different_keys_are_independent():
    limiter = RateLimiter(max_attempts=1, window_seconds=60)
    assert limiter.check("a", now=0.0) is None
    assert limiter.check("b", now=0.0) is None  # a different key, not affected by "a"'s usage
    assert limiter.check("a", now=1.0) is not None


def test_reset_clears_a_key_immediately():
    limiter = RateLimiter(max_attempts=1, window_seconds=60)
    limiter.check("a", now=0.0)
    assert limiter.check("a", now=1.0) is not None
    limiter.reset("a")
    assert limiter.check("a", now=1.0) is None


def test_reset_on_an_unknown_key_does_not_raise():
    RateLimiter(max_attempts=1, window_seconds=60).reset("never-seen")


@pytest.mark.parametrize("kw", [dict(max_attempts=0), dict(max_attempts=-1),
                                dict(window_seconds=0), dict(window_seconds=-1)])
def test_invalid_construction_is_rejected(kw):
    base = dict(max_attempts=1, window_seconds=60)
    base.update(kw)
    with pytest.raises(ValueError):
        RateLimiter(**base)
