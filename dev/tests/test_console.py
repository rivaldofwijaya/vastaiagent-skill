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


def test_warn_prints_the_shared_warning_text():
    stream = Utf8Stream()
    console.warn("context unavailable", stream=stream)
    assert stream.getvalue().strip() == console.warning("context unavailable")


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


def test_money_measured_formats_a_normal_known_value_with_no_tilde():
    """Compute is measured, not estimated - it must never carry money_estimate's `~`,
    which is this bundle's mark for an estimate."""
    assert console.money_measured(0.2081) == "$0.21"


def test_money_measured_marks_a_known_nonzero_subcent_value_distinguishably():
    """The same defect money_estimate closed for estimated figures, on a measured one:
    a real, nonzero sub-cent amount must not render as the same text as free."""
    rendered = console.money_measured(0.0002)
    assert rendered != "$0.00"
    assert rendered != "unknown"
    assert rendered == "<$0.01"


def test_money_measured_reads_a_genuine_exact_zero_as_free():
    assert console.money_measured(0.0) == "$0.00"


def test_money_measured_and_money_estimate_do_not_converge_on_a_genuine_zero():
    """A genuine zero must stay distinguishable as measured vs. estimated - the two
    helpers must not print the same text for two different facts."""
    assert console.money_measured(0.0) == "$0.00"
    assert console.money_estimate(0.0) == "~$0.00"
    assert console.money_measured(0.0) != console.money_estimate(0.0)


def test_money_measured_reports_unknown_for_none():
    assert console.money_measured(None) == "unknown"


def test_money_measured_treats_nan_and_infinity_as_unknown():
    assert console.money_measured(float("nan")) == "unknown"
    assert console.money_measured(float("inf")) == "unknown"
    assert console.money_measured(float("-inf")) == "unknown"


def test_money_measured_does_not_hide_a_negative_value_in_the_subcent_floor():
    rendered = console.money_measured(-0.0002)
    assert rendered != "<$0.01"
    assert rendered != "$0.00"


def test_money_measured_honours_a_three_decimal_precision_request():
    """status.py's hourly-rate display calls this at 3 decimals; the floor must track
    the requested precision, not a hardcoded 2, or a nonzero rate would still print
    "$0.000"."""
    assert console.money_measured(0.2081, decimals=3) == "$0.208"
    rendered = console.money_measured(0.00004, decimals=3)
    assert rendered != "$0.000"
    assert rendered == "<$0.001"
    assert console.money_measured(0.0, decimals=3) == "$0.000"
