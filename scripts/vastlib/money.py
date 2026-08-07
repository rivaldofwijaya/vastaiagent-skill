"""Shared arithmetic for estimated dollar figures.

Rounding a genuinely nonzero charge to zero is the same "unknown is not zero"
mistake made at display time, one step earlier in the pipeline: it turns a real,
tiny charge into a stored $0.00, and every downstream consumer - console.money_
estimate, --json, teardown_summary - then has no way to tell that apart from a
charge that was actually free. console.money_estimate handles the display side
(a known amount that would print as "$0.00" instead prints "~<$0.01");
round_nonzero handles the storage side, so the value reaching display was never
lying to it in the first place.
"""


def round_nonzero(value, decimals=4):
    """Round like the builtin `round`, except a genuinely nonzero value never
    becomes exactly 0.0.

    Ordinary magnitudes are unaffected: round_nonzero(0.20809238776564598, 4) is
    still 0.2081, byte-for-byte what round() would give. Only a value small
    enough that rounding would collapse it to exactly zero is treated specially
    - rather than store a false "$0.00" (a claim the charge was free), the value
    is kept at full precision, so a caller still knows a real, tiny charge
    exists. `None` (unknown) and a genuine exact 0.0 (a real $0.00 rate) both
    pass through unchanged - those are different facts and this function does
    not touch either.
    """
    if value is None:
        return None
    rounded = round(value, decimals)
    if value != 0 and rounded == 0:
        return value
    return rounded
