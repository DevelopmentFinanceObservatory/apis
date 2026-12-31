"""The entry paths live in `raw_text`, `parsed` and, for a described dataset,
`dataset_resubmit`. `params` has their shared prologue values. Core dispatches each module, and
entry modules import shared params and engine services.
"""

from __future__ import annotations
