"""The leading characters a spreadsheet reads as a formula, and the one escape every data file,
heading and codes cell is written with, kept free of format dependencies."""

FORMULA_TRIGGERS = ("=", "+", "-", "@", "\t", "\r")
"""A CSV cell starting with one, after any leading apostrophes, is written with one apostrophe more.
"""


def spreadsheet_safe(text: str) -> str:
    """Removing the added apostrophe recovers the original."""
    if text.lstrip("'").startswith(FORMULA_TRIGGERS):
        return "'" + text
    return text
