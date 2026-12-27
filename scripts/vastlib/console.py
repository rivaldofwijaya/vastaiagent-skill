"""Encoding-safe console output.

A Windows console reporting a legacy code page raises UnicodeEncodeError on a
box-drawing character, which turns a cost summary into a traceback. Everything
user-facing goes through this module.
"""

import math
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
    """Write `text` and a newline, degrading rather than raising.

    Flushed on every line. Python block-buffers stdout when it is a pipe or a file but
    never buffers stderr, so an unflushed run that is captured (`cmd > log 2>&1`) shows
    errors interleaved ahead of the output they followed - which reads as though the
    command carried on after failing.
    """
    stream = stream if stream is not None else sys.stdout
    stream.write(degrade(str(text), stream) + "\n")
    try:
        stream.flush()
    except (ValueError, OSError):
        # A closed or broken stream must not turn into a traceback on the way out.
        pass


def heading(text):
    return "\n{}\n{}".format(text, "─" * max(len(text), 3))


def bullet(text):
    return "• {}".format(text)


def ok(text, stream=None):
    emit("✓ {}".format(text), stream)


def warning(text):
    return "⚠ WARNING: {}".format(text)


def warn(text, stream=None):
    emit(warning(text), stream if stream is not None else sys.stderr)


def error(text, stream=None):
    emit("✗ ERROR: {}".format(text), stream if stream is not None else sys.stderr)


def _format_dollar_amount(value, decimals, prefix):
    """Shared three-state logic behind money_estimate and money_measured.

    Kept as one function so the two callers cannot drift apart - one changing its
    threshold or its unknown-handling without the other reintroducing the exact
    inconsistency this pair of helpers exists to remove. `prefix` is the only axis
    they differ on: "~" for an estimate, "" for a measured figure - the tilde is
    this bundle's mark for an estimate and must never land on a measured one.

    `None` and any non-finite value (NaN, +-inf) render "unknown": an unknown
    amount, not a dollar figure. A known, nonzero value that would round to zero
    at `decimals` places (a real sub-`decimals` charge) renders as an explicit
    floor - e.g. "<$0.01" at 2 decimals - instead of "$0.00", which would falsely
    claim the charge was free. A genuine exact zero still prints "$0.00" (or
    "$0.000" at 3 decimals) - it really is free, a different fact from "we know
    it's not zero but can't show it at this precision". A negative value is a
    domain anomaly, not a routine sub-precision amount, so it is never folded
    into the floor - that would erase its sign and disguise the anomaly as a
    normal small charge; it prints with its sign instead, so it stays visible.
    """
    if value is None or not math.isfinite(value):
        return "unknown"
    threshold = 10 ** -decimals
    if 0 < value < threshold:
        return "{}<${:.{}f}".format(prefix, threshold, decimals)
    return "{}${:.{}f}".format(prefix, value, decimals)


def money_estimate(value):
    """Format a `~`-prefixed, 2-decimal estimated dollar amount, or "unknown".

    See _format_dollar_amount for the shared three-state logic. This is the
    estimated-money form: a known sub-cent amount renders "~<$0.01" rather than
    "~$0.00". For the measured counterpart (no tilde), see money_measured.
    """
    return _format_dollar_amount(value, 2, "~")


def money_measured(value, decimals=2):
    """Format a plain, `decimals`-precision measured dollar amount, or "unknown".

    See _format_dollar_amount for the shared three-state logic. Compute is
    measured, not estimated, so this never carries money_estimate's `~` prefix -
    applying it here would misreport what kind of number this is. `decimals`
    generalizes the same floor behaviour to whatever precision the caller needs
    (2 for a dollar total, 3 for a $/hr rate): a known nonzero value that would
    round to zero at that precision renders "<$0.01" (or "<$0.001" at 3
    decimals) instead of "$0.00"/"$0.000".
    """
    return _format_dollar_amount(value, decimals, "")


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
