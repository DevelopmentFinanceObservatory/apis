"""Which engine computed a toolkit result: its build, frame grammar and reduction policy.

Any change that could move a computed number must move one of the three, so that `content_version`
moves with it.
"""

from __future__ import annotations

from dfo_frame_grammar import FRAME_GRAMMAR_VERSION
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

ENGINE_VERSION = "0.9.2"

# Bumped separately, since a reduction policy can change independently of the engine's build.
REDUCTION_POLICY_VERSION = "0.3.0"


@dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class ExecutionIdentity:
    """Which engine computed a toolkit result."""

    engine_version: str
    frame_grammar_version: str
    reduction_policy_version: str

    def canonical_string(self) -> str:
        """The pipe-joined form hashed into `content_version`. No field may contain a `|`."""
        return f"{self.engine_version}|{self.frame_grammar_version}|{self.reduction_policy_version}"


def current_execution_identity() -> ExecutionIdentity:
    return ExecutionIdentity(
        engine_version=ENGINE_VERSION,
        frame_grammar_version=FRAME_GRAMMAR_VERSION,
        reduction_policy_version=REDUCTION_POLICY_VERSION,
    )
