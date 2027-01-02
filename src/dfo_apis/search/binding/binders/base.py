"""The interface the engine elects a shape through."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from dfo_apis.search.binding.bind import CandidateMenu, _UniversalBindOutput
    from dfo_apis.search.binding.binders.house_policy import PolicyChoice, PolicyName, PolicyPool
    from dfo_apis.search.families.shape import Pool, ShapeDraft
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_apis.search.reading.frame import Frame
    from dfo_apis.search.reading.interpretation import Interpretation
    from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch, QualifierTie
    from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM


class ApplyPolicies(Protocol):
    """The house-policy step. A binder calls it exactly once on a reply that elects a menu shape and
    never otherwise.
    """

    def __call__(
        self,
        pool: PolicyPool,
        *,
        ratings: Mapping[int, float] | None = None,
        holds: Mapping[int, bool] | None = None,
        drafts: Sequence[SlotBindingDraft] | None = None,
    ) -> PolicyChoice: ...


class PolicyChoosesOn(Protocol):
    """Whether a house policy would choose between the values of `axis` over these menu shapes. Runs
    no policy step.
    """

    def __call__(
        self, indices: Sequence[int], axis: str, *, policies: Sequence[PolicyName] | None = ...
    ) -> bool: ...


class PolicyContractError(Exception):
    """A binder broke the house-policy contract, and the part refuses."""


@dataclass(frozen=True, slots=True, kw_only=True)
class BindRequest:
    """One bind call. `shapes` is in rank order and the per-shape sequences run parallel to it.

    Every word later rated on the elected shape must be in its `nominated_words`, so a binder may
    answer the rating in the bind.
    """

    variable: str
    shapes: list[ShapeDraft]
    admitted_qualifiers: Sequence[tuple[QualifierMatch, ...]] = ()
    admitted_ties: Sequence[tuple[QualifierTie, ...]] = ()
    withheld_measure_axes: frozenset[str] = frozenset()
    dropped_qualifier_phrases: tuple[str, ...] = ()
    candidate_menus: Sequence[tuple[CandidateMenu, ...]] = ()
    nominated_words: Sequence[tuple[str, ...]] = ()
    frame: Frame | None = None
    refused: Sequence[Interpretation] = ()
    availability: Sequence[bool | None] = ()
    query_text: str | None
    apply_policies: ApplyPolicies
    policy_chooses_on: PolicyChoosesOn | None = None
    part: int | None = None
    pool: Pool | None = None

    def without_policies(self) -> BindRequest:
        """For keeping past the election: the callbacks read state that refers to the result, so
        keeping them would leave a reference cycle.
        """
        return replace(self, apply_policies=_no_policies, policy_chooses_on=None)


def _no_policies(
    pool: PolicyPool,
    *,
    ratings: Mapping[int, float] | None = None,
    holds: Mapping[int, bool] | None = None,
    drafts: Sequence[SlotBindingDraft] | None = None,
) -> PolicyChoice:
    raise PolicyContractError("the house policies ran after the election")


@dataclass(frozen=True, slots=True, kw_only=True)
class BindResult:
    """A binder's answer to one `BindRequest`.

    `output` has the engine's rules applied and the policies' election, but still has drafts on
    slots the shape lacks. `none_first` means "none of the shapes" rated top, so the UN pass may
    replace the answer. `redraft` is `None` unless the answers cover every menu shape.
    """

    output: _UniversalBindOutput
    binder: str
    policy_pool: PolicyPool | None = None
    policy_choice: PolicyChoice | None = None
    scores: Mapping[str, Sequence[float] | float] = field(default_factory=dict)
    none_first: bool = False
    stated_words: Mapping[tuple[int, str], float] = field(default_factory=dict)
    redraft: Callable[[int], Sequence[SlotBindingDraft]] | None = field(default=None, compare=False)
    jev_ms: int | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class StatedWordsRequest:
    """One rating of the words the coverage readers leave unread on the elected shape.

    `served` is empty before a read. `on_bind_menu` is False for a shape seated after the menu,
    whose words the bind rated none of.
    """

    variable: str
    shape: ShapeDraft
    shape_index: int | None
    words: tuple[str, ...]
    bindings: tuple[SlotBindingDraft, ...]
    decision: BindResult | None
    served: tuple[str, ...] = ()
    on_bind_menu: bool = True
    part: int | None = None
    pool: Pool | None = None


class Binder(Protocol):
    @property
    def name(self) -> str:
        """The response cache key includes it."""
        ...

    @property
    def model(self) -> str:
        """The response cache key includes it."""
        ...

    @property
    def reads_query_text(self) -> bool:
        """Whether the model reads the query text, so two queries with one reading can bind
        differently.
        """
        ...

    async def bind(
        self, request: BindRequest, *, llm: SupportsLLM
    ) -> tuple[BindResult, dict | None]:
        """Raises `LLMOutputRefused` for a reply the bind schema refuses."""
        ...

    async def rate_words_stated(
        self, request: StatedWordsRequest, *, llm: SupportsLLM
    ) -> tuple[Mapping[str, float], dict | None]:
        """For each rated word, the probability that the selected reading states what it names.

        A word left out counts as stated. Also returns token usage. Raises `LLMInfraError` for a
        failed read.
        """
        ...
