"""Encoding-safe console output.

A Windows console reporting a legacy code page raises UnicodeEncodeError on a
box-drawing character, which turns a cost summary into a traceback. Everything
user-facing goes through this module.
"""

import sys

_REPLACEMENTS = (
    ("✓", "[ok]"),
    ("✔", "[ok]"),
    ("✗", "[x]"),
    ("✘", "[x]"),
    ("⚠", "[!]"),
    ("→", "->"),
    ("←", "<-"),
    ("—", "--"),
    ("–", "-"),
    ("…", "..."),
    ("•", "*"),
    ("└─", "`-"),
    ("├─", "|-"),
    ("─", "-"),
    ("│", "|"),
    ("┌", "+"),
    ("┐", "+"),
    ("└", "+"),
    ("┘", "+"),
)


def supports_unicode(stream=None):
    """True when `stream` can encode the characters we would like to use."""
    stream = stream if stream is not None else sys.stdout
    encoding = getattr(stream, "encoding", None) or "ascii"
    try:
        "".join(pair[0] for pair in _REPLACEMENTS).encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return False
    return True


def degrade(text, stream=None):
    """Return `text` with symbols replaced by ASCII when the stream needs it."""
    if supports_unicode(stream):
        return text
    for fancy, plain in _REPLACEMENTS:
        text = text.replace(fancy, plain)
    encoding = getattr(stream if stream is not None else sys.stdout, "encoding", None) or "ascii"
    return text.encode(encoding, errors="replace").decode(encoding, errors="replace")


def emit(text, stream=None):
    """Write `text` and a newline, degrading rather than raising."""
    stream = stream if stream is not None else sys.stdout
    stream.write(degrade(str(text), stream) + "\n")


def heading(text):
    return "\n{}\n{}".format(text, "─" * max(len(text), 3))


def bullet(text):
    return "• {}".format(text)


def ok(text, stream=None):
    emit("✓ {}".format(text), stream)


def warn(text, stream=None):
    emit("⚠ WARNING: {}".format(text), stream if stream is not None else sys.stderr)


def error(text, stream=None):
    emit("✗ ERROR: {}".format(text), stream if stream is not None else sys.stderr)


def money_estimate(value, decimals=2):
    """Format a `~`-prefixed estimated dollar amount, or "unknown" for `None`.

    A known, nonzero value that would round to zero at `decimals` places (a real
    sub-cent charge) renders as an explicit floor - "~<$0.01" - instead of
    "~$0.00". The naive "~${:.2f}".format(value) collapses that case into the
    same text as a free transfer, which is a false claim: the charge is real, we
    just rounded it away. A genuine exact zero (a real $0.00/GB rate) still
    prints "~$0.00" - it really is free, and that is a different fact from "we
    know it's not zero but can't show the cents".
    """
    if value is None:
        return "unknown"
    threshold = 10 ** (-decimals)
    if value != 0 and abs(value) < threshold:
        return "~<${:.{}f}".format(threshold, decimals)
    return "~${:.{}f}".format(value, decimals)


def table(headers, rows):
    """Render a left-aligned plain-text table with two spaces between columns."""
    all_rows = [list(headers)] + [list(row) for row in rows]
    widths = []
    for column in range(len(headers)):
        widths.append(max(len(str(row[column])) for row in all_rows))
    lines = []
    for row in all_rows:
        cells = []
        for column, cell in enumerate(row):
            cells.append(str(cell).ljust(widths[column]))
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines)
