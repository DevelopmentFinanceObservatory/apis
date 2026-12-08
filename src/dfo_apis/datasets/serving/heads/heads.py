from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Sequence

from dfo_apis.datasets.identities.adapter import member_read_bounds, rehydrate_definition
from dfo_apis.datasets.render.renditions import FRAME_FILE_OPTIONS
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.heads.current import (
    judge_settled_head,
    serve_current,
    settled_version,
)
from dfo_apis.datasets.serving.heads.head_freshness import (
    HeadRead,
)
from dfo_apis.datasets.serving.heads.kinds.spec_id import resolve_served_definition
from dfo_apis.datasets.serving.reads.definition_deps import (
    DefinitionDeps,
    HeadLoader,
)
from dfo_apis.datasets.serving.reads.frame_rendering import (
    Trigger,
)
from dfo_apis.datasets.wire.codes.materialise import MemberNotResolvable
from dfo_apis.datasets.wire.models.manifest import Manifest
from dfo_apis.datasets.wire.models.mint import MintOptions
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.platform.wire.problem import ProblemIssue, Refusal


class SpecNotFound(Refusal):
    """A valid subject id is absent from the registry. It maps to `spec_not_found`, 404."""

    code = "spec_not_found"

    def __init__(self, *, id: str) -> None:
        self.id = id
        super().__init__(f"no definition is registered at id {id!r}")


class DefinitionMemberNotResolvable(Refusal):
    """Unresolvable members on retrieval.

    It maps to `member_not_resolvable`, 422, without a pointer.

    `truncated` is true when the member list was capped, and `retryable` includes the
    wrapped `MemberNotResolvable`'s.
    """

    code = "member_not_resolvable"

    def __init__(
        self, *, members: tuple[str, ...], truncated: bool = False, retryable: bool = False
    ) -> None:
        self.members = members
        self.issues = tuple(ProblemIssue(member=member) for member in members)
        self.truncated = truncated
        self.retryable = retryable
        detail = f"member(s) did not resolve to exactly one registered shape: {members!r}"
        if truncated:
            detail += "; more members disagreed than are named here"
        super().__init__(detail)

    @classmethod
    def wrapping(cls, exc: MemberNotResolvable) -> DefinitionMemberNotResolvable:
        """The retrieval form of the mint's refusal `exc`."""
        return cls(members=exc.members, truncated=exc.truncated, retryable=exc.retryable)


def _served_or_none(
    *, spec_id: str, deps: DefinitionDeps, trace_id: str | None = None
) -> StoredDefinition | None:
    """The served definition of the registered id `spec_id` (`resolve_served_definition`),
    or `None` for an unregistered id."""
    stored = deps.spec_reader.read_definition(spec_id)
    if stored is None:
        return None
    return resolve_served_definition(
        stored,
        code_index=deps.code_index,
        registry=deps.registry,
        trace_id=trace_id,
    )


def served_spec(
    *, spec_id: str, deps: DefinitionDeps, trace_id: str | None = None
) -> StoredDefinition:
    """`_served_or_none`, raising `SpecNotFound` for an unregistered id."""
    stored = _served_or_none(spec_id=spec_id, deps=deps, trace_id=trace_id)
    if stored is None:
        raise SpecNotFound(id=spec_id)
    return stored


def _rehydrate_stored(
    stored: StoredDefinition, *, deps: DefinitionDeps
) -> Sequence[MaterialisationRequest]:
    """Rehydrate a registered spec, its member walk bounded by `member_read_bounds`."""
    try:
        _shapes, requests = rehydrate_definition(
            stored,
            graph=deps.graph,
            enumerator=deps.enumerator,
            code_index=deps.code_index,
            bounds=member_read_bounds(deps.settings, request_deadline=deps.deadline),
        )
    except MemberNotResolvable as exc:
        raise DefinitionMemberNotResolvable.wrapping(exc) from exc
    return requests


def serve_spec(
    *,
    stored: StoredDefinition,
    options: MintOptions | None,
    trigger: Trigger,
    deps: DefinitionDeps,
    trace_id: str | None,
    load_head: HeadLoader | None = None,
    head_read: HeadRead | None = None,
    revoked_under: Sequence[str] = (),
    requests: Sequence[MaterialisationRequest] | None = None,
    on_materialised: Callable[[str], None] | None = None,
) -> Manifest:
    """Serve the served definition `stored` through `serve_current`, rehydrating it at most
    once and only when the head cannot answer. `requests`, the members a caller has already
    admitted, replace the rehydration. `load_head`, `head_read`, `revoked_under` and
    `on_materialised` are `serve_current`'s. A refusal the rebuild's admission or
    materialisation raises loses its mint-body pointer (`strip_pointer`)."""

    @functools.cache
    def _requests() -> Sequence[MaterialisationRequest]:
        if requests is not None:
            return requests
        with phase("resolve"):
            return _rehydrate_stored(stored, deps=deps)

    return serve_current(
        stored,
        resolve_requests=_requests,
        options=options,
        trigger=trigger,
        deps=deps,
        trace_id=trace_id,
        load_head=load_head,
        head_read=head_read,
        strip_pointer=True,
        revoked_under=revoked_under,
        on_materialised=on_materialised,
    )


@dataclasses.dataclass(frozen=True)
class JudgedHead:
    """A head of a newest analysis root judged with no rebuild (`judge_head`): `version` the
    version a kept head serves, else `None` with `head_read` naming why it rebuilds.
    `requests` resolves the served definition's members at most once across the judgement
    and the rebuild."""

    version: str | None
    head_read: HeadRead | None
    requests: Callable[[], Sequence[MaterialisationRequest]]


def judge_head(
    *, stored: StoredDefinition, deps: DefinitionDeps, trace_id: str | None, unusable: str | None
) -> JudgedHead:
    """The head of the served definition `stored` judged as `settle_head` judges it, a kept
    head's frame renewed when aged, and nothing rebuilt (`current.judge_settled_head`), so
    a caller settling several heads knows which rebuild before any does.

    Raises:
        As `current.judge_settled_head`.
    """

    @functools.cache
    def requests() -> Sequence[MaterialisationRequest]:
        with phase("resolve"):
            return _rehydrate_stored(stored, deps=deps)

    judged = judge_settled_head(
        stored, requests=requests, deps=deps, trace_id=trace_id, unusable=unusable
    )
    if isinstance(judged, HeadRead):
        return JudgedHead(version=None, head_read=judged, requests=requests)
    return JudgedHead(version=judged.content_version, head_read=None, requests=requests)


def settle_head(
    *,
    stored: StoredDefinition,
    deps: DefinitionDeps,
    trace_id: str | None,
    unusable: str | None = None,
    inline: bool = True,
    on_materialised: Callable[[str], None] | None = None,
    judged: JudgedHead | None = None,
) -> str:
    """The dataset version a newest analysis root of the served definition `stored` reads, its
    head judged as a GET judges it (`serve_spec`): a head the judgement keeps answers when its
    version's stored frame is servable or, aged out with its object present, renews
    (`current.settled_version`), and any other head rebuilds, inline under the sync budget and
    as an operation past it. A head whose version links `unusable`, a stored frame a read found
    missing or corrupt, rebuilds. Without `inline` every rebuild is submitted as an operation
    (`DefinitionDeps.inline_rebuilds`). The serve names the bare frame file
    (`render.FRAME_FILE_OPTIONS`), since a serve naming no rendering refuses an estimate over
    the inline ceiling where this one submits an operation, and a rebuild makes the raw version
    and that file alone. A root's rendering of the version is made when the root is read.
    Returns the raw version a rebuild of this call materialised, which `on_materialised` is
    told of, else the version of the head it kept. Revocations under the served id refuse
    here, and those under an id a root posted refuse when that root reads the version.
    `judged`, the head `judge_head` judged, is settled from that judgement: a kept head
    answers its version, and any other rebuilds with no second read or judgement of it.

    Raises:
        OperationSubmitted: The rebuild is queued, or failed for good.
        As `serve_spec`.
    """
    if judged is not None and judged.version is not None:
        return judged.version
    materialised: list[str] = []

    def rebuilt(content_version: str) -> None:
        materialised.append(content_version)
        if on_materialised is not None:
            on_materialised(content_version)

    serving = deps if inline else dataclasses.replace(deps, inline_rebuilds=False)
    manifest = serve_spec(
        stored=stored,
        options=FRAME_FILE_OPTIONS,
        trigger="get",
        deps=serving,
        trace_id=trace_id,
        load_head=lambda content_version, _snapshot: settled_version(
            stored.spec_id, content_version, deps=serving, unusable=unusable
        ),
        head_read=judged.head_read if judged is not None else None,
        requests=judged.requests() if judged is not None else None,
        on_materialised=rebuilt,
    )
    return materialised[-1] if materialised else manifest.content_version
