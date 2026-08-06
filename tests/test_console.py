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
