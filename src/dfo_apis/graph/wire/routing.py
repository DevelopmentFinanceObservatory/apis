"""The Graph id syntax and size limit used by requests and operations."""

DCID_PATTERN = r"[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*"
DCID_MAX_LENGTH = 512
DCID_CHARACTERS = "letters, digits, _, ., - and / between parts"
