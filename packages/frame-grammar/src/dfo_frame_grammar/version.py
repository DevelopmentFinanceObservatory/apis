"""`FRAME_GRAMMAR_VERSION` is the semver of `contract/docs/frame-grammar-v1.md`, which states the
rules for bumping it.

Every change to the document bumps it. Major means frame bytes change or a valid frame becomes
invalid. Minor is additive, or a new `content_version` family. Patch is prose only. Readers take a
new minor before any producer writes the addition.

It is not `grammar.FRAME_VERSION`, which is hashed into frame bytes. Neither enters a
`content_version` preimage.
"""

from __future__ import annotations

FRAME_GRAMMAR_VERSION = "1.3.0"
