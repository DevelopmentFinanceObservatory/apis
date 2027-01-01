"""How long a worker claim owns an operation. These sit apart from the worker, which imports
`operations.store`.
"""

from __future__ import annotations

# Counted from the claim time. No write starts after it.
RUN_DEADLINE_SECONDS = 1_500

# The margin covers writes that started before the deadline, and it stays under Cloud Tasks'
# `DISPATCH_DEADLINE_SECONDS`.
LEASE_SECONDS = RUN_DEADLINE_SECONDS + 120

__all__ = ["LEASE_SECONDS", "RUN_DEADLINE_SECONDS"]
