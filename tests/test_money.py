import pytest

from vastlib import money


def test_round_nonzero_matches_round_for_ordinary_magnitudes():
    """No behavior change for the common case: this must be byte-for-byte what
    round() already gave."""
    assert money.round_nonzero(0.20809238776564598, 4) == round(0.20809238776564598, 4)
    assert money.round_nonzero(0.20809238776564598, 4) == 0.2081


def test_round_nonzero_never_collapses_a_genuine_nonzero_value_to_zero():
    """Live evidence: offer 35822237's true transfer charge was 1.4551915228366852e-05,
    which round(x, 4) collapses to exactly 0.0 - a stored claim of "free" for a real,
    known, nonzero charge."""
    tiny = 1.4551915228366852e-05
    assert round(tiny, 4) == 0.0  # confirms the bug this guards against
    result = money.round_nonzero(tiny, 4)
    assert result != 0.0
    assert result == pytest.approx(tiny)


def test_round_nonzero_leaves_a_genuine_exact_zero_alone():
    """A real $0.00 rate is genuinely free; it must stay 0.0, not be treated as if it
    were some collapsed nonzero value."""
    assert money.round_nonzero(0.0, 4) == 0.0


def test_round_nonzero_passes_none_through():
    assert money.round_nonzero(None, 4) is None


def test_round_nonzero_defaults_to_four_decimals():
    assert money.round_nonzero(1.23456) == 1.2346
