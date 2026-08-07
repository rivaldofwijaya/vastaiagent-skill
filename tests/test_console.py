import io

from vastlib import console


class LegacyStream(io.StringIO):
    encoding = "cp1252"


class Utf8Stream(io.StringIO):
    encoding = "utf-8"


def test_supports_unicode_true_for_utf8():
    assert console.supports_unicode(Utf8Stream()) is True


def test_supports_unicode_false_for_legacy_encoding():
    assert console.supports_unicode(LegacyStream()) is False


def test_degrade_replaces_symbols_on_legacy_stream():
    out = console.degrade("✓ ok → next └─ leaf", LegacyStream())
    assert out == "[ok] ok -> next `- leaf"


def test_degrade_is_identity_on_utf8_stream():
    text = "✓ café"
    assert console.degrade(text, Utf8Stream()) == text


def test_emit_never_raises_on_legacy_stream():
    stream = LegacyStream()
    console.emit("✓ café — done", stream)
    assert "UnicodeEncodeError" not in stream.getvalue()
    assert stream.getvalue().strip().startswith("[ok]")


def test_table_aligns_columns():
    text = console.table(["gpu", "dph"], [["RTX 4090", "0.34"], ["L40S", "0.85"]])
    lines = text.splitlines()
    assert lines[0].startswith("gpu       dph")
    assert lines[1].startswith("RTX 4090  0.34")


def test_money_estimate_formats_a_normal_known_value():
    assert console.money_estimate(0.2081) == "~$0.21"


def test_money_estimate_reports_unknown_for_none():
    """None is genuinely unknown and must not be confused with a known sub-cent amount."""
    assert console.money_estimate(None) == "unknown"


def test_money_estimate_marks_a_known_nonzero_subcent_value_distinguishably():
    """Live evidence (offer 24936690): inet_down_cost=1.3020833333333334e-05 produced a
    real, nonzero transfer_usd_once of 0.0002 that "~${:.2f}" formatting rendered as
    "~$0.00" -- a false claim the transfer was free. It must render distinguishably from
    both "unknown" and a genuine "~$0.00"."""
    rendered = console.money_estimate(0.0002)
    assert rendered != "~$0.00"
    assert rendered != "unknown"
    assert rendered == "~<$0.01"


def test_money_estimate_reads_a_genuine_exact_zero_as_free():
    """A real $0.00/GB rate really is free; it must not be conflated with the sub-cent
    "we know it's not zero but it rounds away" case."""
    assert console.money_estimate(0.0) == "~$0.00"


def test_money_estimate_does_not_hide_a_negative_value_in_the_subcent_floor():
    """A negative charge is an anomaly, not a normal sub-cent estimate. Silently folding
    it into the same "~<$0.01" floor as a positive sub-cent amount would erase the sign
    and mask the anomaly as routine."""
    rendered = console.money_estimate(-0.0002)
    assert rendered != "~<$0.01"
    assert rendered != "~$0.00"


def test_money_estimate_treats_nan_as_unknown_not_a_dollar_figure():
    """A non-finite value is not a known amount; it belongs with "unknown", not printed
    literally as "~$nan"."""
    assert console.money_estimate(float("nan")) == "unknown"


def test_money_estimate_treats_infinity_as_unknown_not_a_dollar_figure():
    assert console.money_estimate(float("inf")) == "unknown"
    assert console.money_estimate(float("-inf")) == "unknown"
