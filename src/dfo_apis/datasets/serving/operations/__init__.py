"""Async operation submission, dispatch, worker execution and task authorisation.

The worker calls the shared serve functions after admission, so the sync budget runs once.
"""

from __future__ import annotations
