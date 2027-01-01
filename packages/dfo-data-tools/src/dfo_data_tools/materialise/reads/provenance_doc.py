"""Source documentation and citations, from the origin catalogue and from a node and its Dataset and
Provenance children in the graph.

Roll-ups use the functions the catalogue job uses for the source index, so a card and its page
agree. `UNRESOLVED_NODE` is filtered from every property tuple after each graph read, which also
protects the `isPartOf` and `source` lookups that choose the parent Dataset and publisher.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Protocol

from dfo_provenance_docs import (
    MAX_DOCUMENT_BYTES,
    ChangelogRelease,
    DocumentError,
    DocumentErrorReason,
    TransformationStep,
    decode_mcf_text,
    parse_changelog,
    parse_notes,
    parse_prose,
    parse_transformations,
)

from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.arcs import display_name
from dfo_data_tools.datacommons.graph.wire.records import ArcTarget, SubjectPage
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.origin_catalogue.serving.card_facts import (
    DATASET_TYPE,
    DOCUMENT_PROPERTIES,
    LICENCE_PROPERTIES,
    PROVENANCE_TYPE,
    agreed_child_value,
    card_facts_of,
    first_dataset_parent,
    licence_labels_of,
    licence_of,
    node_label,
    publisher_node_of,
    source_documentation_of,
    without_unresolved,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    CardFacts,
    Catalogue,
    ProvenanceRow,
    SourceDocumentation,
    SourceRef,
    entry_ref,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DataCommons
from dfo_data_tools.indexes.source_facts.member_folds import dataset_origin, row_licence
from dfo_data_tools.materialise.reads.cadence import known_cadence_label
from dfo_data_tools.platform.vocabulary.declared_roles import axis_noun
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

if TYPE_CHECKING:
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex

logger = logging.getLogger(__name__)

NODE_PROPERTIES: tuple[str, ...] = ("typeOf", "name", "url", "isPartOf", "source")

DATASET_PROPERTIES: tuple[str, ...] = ("name", "url", "isPartOf")
# `typeOf`, since only a parent typed Dataset counts.
_PARENT_DATASET_PROPERTIES: tuple[str, ...] = ("typeOf", *DATASET_PROPERTIES)

PUBLISHER_PROPERTIES: tuple[str, ...] = ("name",)

ROLLUP_PROPERTIES: tuple[str, ...] = (
    "licenseType",
    "sourceReleaseFrequency",
    "lastDataRefreshDate",
    "nextDataRefreshDate",
    "earliestObservationDate",
    "latestObservationDate",
    "licenseAttribution",
    "license",
    "sourceDataUrl",
    "partialObservationDate",
)

_TRANSFORMATIONS, _CHANGELOG, _METHODOLOGY, _NOTES = DOCUMENT_PROPERTIES
DocumentMember = Literal[
    "transformation_log", "version_history", "methodology.description", "data_notes"
]
DOCUMENT_MEMBERS: dict[str, DocumentMember] = {
    _TRANSFORMATIONS: "transformation_log",
    _CHANGELOG: "version_history",
    _METHODOLOGY: "methodology.description",
    _NOTES: "data_notes",
}

# `url` fills a missing Dataset URL.
SOLE_CHILD_PROPERTIES: tuple[str, ...] = ("description", "url")

# JSON escaping spells one decoded byte in at most six characters, so a longer stored value cannot
# decode within `MAX_DOCUMENT_BYTES`.
_MAX_STORED_DOCUMENT_CHARS = 6 * MAX_DOCUMENT_BYTES

_MAX_DATASET_CHILDREN = 256

CONFLICTING_VALUES: Literal["conflicting_values"] = "conflicting_values"


class NodeArcsReader(Protocol):
    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        """Missing nodes map to `None`."""
        ...


class ProvenanceNameReader(Protocol):
    def node_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        """Missing nodes map to `None`."""
        ...


class ProvenanceGraphReader(NodeArcsReader, Protocol):
    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        """`SubjectPage.truncated` marks a partial result."""
        ...


class SourceDocumentNotFound(Exception):
    """The node is absent, or the catalogue admits no Provenance child of the Dataset."""

    def __init__(self, dcid: str, *, detail: str | None = None) -> None:
        self.dcid = dcid
        super().__init__(detail or f"graph does not hold {dcid!r}")


class NotASourceNode(Exception):
    """The node's `typeOf` is neither `Dataset` nor `Provenance`."""

    def __init__(self, dcid: str, type_of: tuple[str, ...]) -> None:
        self.dcid = dcid
        self.type_of = type_of
        found = "/".join(type_of) if type_of else "no recognised type"
        super().__init__(
            f"{dcid!r} is a {found} node, not a Dataset or Provenance; this door "
            "documents a publication, not a publisher"
        )


class TooManyChildProvenances(Exception):
    """A partial child set could hide a licence or cadence conflict."""

    def __init__(self, dataset_dcid: str) -> None:
        self.dataset_dcid = dataset_dcid
        super().__init__(
            f"{dataset_dcid!r} reported more than {_MAX_DATASET_CHILDREN} Provenance "
            "children; refusing to roll up a truncated child set"
        )


@dataclass(frozen=True)
class DocumentIssue:
    """A document property that could not be served.

    `line` is 1-based in the decoded document.
    """

    member: DocumentMember
    reason: DocumentErrorReason | Literal["conflicting_values"]
    line: int | None


@dataclass(frozen=True, slots=True)
class CoverageFacts:
    """`currencies` are sorted ISO 4217 codes, empty when none is known."""

    currencies: tuple[str, ...] = ()
    granularity: str | None = None


_NO_COVERAGE_FACTS = CoverageFacts()

_FLOW_AXES: frozenset[RoleAxis | None] = frozenset({"origin", "destination"})


def coverage_facts_from_index(
    index: CoverageIndex, provenance_dcids: tuple[str, ...]
) -> CoverageFacts:
    """The `coverage_facts_of` lookup that `read_provenance_doc` takes, from the coverage index.

    A granularity is stated only when every Provenance has coverage, all share one labelled period
    and the union of their role axes is the flow pair. The union is the finest granularity a source
    serves. A failure empties only that fact; this does not raise.
    """
    return CoverageFacts(
        currencies=_guarded_fact("currencies", _currencies_of, (), index, provenance_dcids),
        granularity=_guarded_fact("granularity", _granularity_of, None, index, provenance_dcids),
    )


def _guarded_fact[T](
    fact: str,
    derive: Callable[[CoverageIndex, tuple[str, ...]], T],
    empty: T,
    index: CoverageIndex,
    provenance_dcids: tuple[str, ...],
) -> T:
    try:
        return derive(index, provenance_dcids)
    except Exception:
        logger.warning(
            "Could not derive %s for Provenances %s from the coverage index; it is empty",
            fact,
            list(provenance_dcids),
            exc_info=True,
        )
        return empty


def _currencies_of(index: CoverageIndex, provenance_dcids: tuple[str, ...]) -> tuple[str, ...]:
    currencies = index.provenance_currencies
    return tuple(
        sorted({code for provenance in provenance_dcids for code in currencies.get(provenance, ())})
    )


def _granularity_of(index: CoverageIndex, provenance_dcids: tuple[str, ...]) -> str | None:
    shapes_by_provenance = index.provenance_shapes
    if not all(provenance in shapes_by_provenance for provenance in provenance_dcids):
        return None
    shapes = [shapes_by_provenance[provenance] for provenance in provenance_dcids]
    periods = {period for shape in shapes for period in shape.observation_periods}
    axes = frozenset(axis for shape in shapes for axis_set in shape.role_axes for axis in axis_set)
    if len(periods) != 1 or axes != _FLOW_AXES:
        return None
    (period,) = periods
    label = known_cadence_label(period)
    if label is None:
        return None
    return f"{label}, by {axis_noun('origin')} and {axis_noun('destination')}"


@dataclass(frozen=True)
class ProvenanceDoc:
    """`gaps` names every empty member in spec order."""

    dcid: str
    provenances: tuple[str, ...]
    """The node itself for an orphan Provenance, else every Provenance child of its Dataset."""
    name_of_source: str | None
    publisher: str | None
    source: SourceRef | None
    data_commons: DataCommons | None
    description: str | None
    source_url: str | None
    source_data_url: str | None
    citation: str | None
    license_type: str | None
    license_url: str | None
    update_cadence: str | None
    last_update: str | None
    next_expected_update: str | None
    years_covered: str | None
    granularity: str | None
    currencies: tuple[str, ...]
    methodology: str | None
    data_notes: tuple[str, ...]
    transformation_log: tuple[TransformationStep, ...]
    version_history: tuple[ChangelogRelease, ...]
    document_errors: tuple[DocumentIssue, ...]
    gaps: tuple[str, ...]


def _first(values: tuple[str, ...]) -> str | None:
    return values[0] if values else None


def read_document[T](
    arcs: Mapping[str, tuple[str, ...]],
    prop: str,
    parse: Callable[[str], T],
    *,
    dcid: str,
    issues: list[DocumentIssue],
) -> T | None:
    """`None` when the property is absent or refused; a refusal appends a `DocumentIssue` and warns."""
    member = DOCUMENT_MEMBERS[prop]
    distinct = tuple(dict.fromkeys(arcs.get(prop, ())))
    if not distinct:
        return None
    if len(distinct) > 1:
        issue = DocumentIssue(member=member, reason=CONFLICTING_VALUES, line=None)
        detail = f"{len(distinct)} distinct values"
    elif len(distinct[0]) > _MAX_STORED_DOCUMENT_CHARS:
        issue = DocumentIssue(
            member=member, reason=DocumentErrorReason.DOCUMENT_TOO_LARGE, line=None
        )
        detail = (
            f"the stored value is {len(distinct[0])} characters, past the "
            f"{_MAX_STORED_DOCUMENT_CHARS}-character ceiling of an escaped "
            f"{MAX_DOCUMENT_BYTES}-byte document"
        )
    else:
        try:
            return parse(decode_mcf_text(distinct[0]))
        except DocumentError as exc:
            issue = DocumentIssue(member=member, reason=exc.reason, line=exc.line)
            detail = exc.detail
    issues.append(issue)
    logger.warning(
        "Source document %s: %s unusable (reason=%s, line=%s): %s",
        dcid,
        member,
        issue.reason,
        issue.line,
        detail,
    )
    return None


def _parent_dataset(
    graph: ProvenanceGraphReader, parents: tuple[str, ...], *, deadline: float | None
) -> tuple[str | None, dict[str, tuple[str, ...]] | None]:
    """`(None, None)` for an orphan."""
    if not parents:
        return None, None
    parent_arcs = without_unresolved(
        graph.node_arcs_many(
            list(parents), properties=_PARENT_DATASET_PROPERTIES, deadline=deadline
        )
    )
    return first_dataset_parent(parents, parent_arcs)


def read_provenance_doc(
    graph: ProvenanceGraphReader,
    dcid: str,
    *,
    deadline: float | None = None,
    catalogue: Catalogue | None = None,
    coverage_facts_of: Callable[[tuple[str, ...]], CoverageFacts] | None = None,
) -> ProvenanceDoc:
    """Assemble source documentation for a Dataset or Provenance.

    Raises `SourceDocumentNotFound`, `NotASourceNode` or `TooManyChildProvenances`. A Provenance the
    catalogue lists with no Dataset is an orphan whatever its `isPartOf` parents, so the page
    matches its catalogue entry. A node typed both ways is a Dataset.

    `deadline` is an absolute `time.monotonic()` value passed to every read. `coverage_facts_of`
    runs after the graph reads and must not raise.
    """
    node_arcs = without_unresolved(
        graph.node_arcs_many([dcid], properties=NODE_PROPERTIES, deadline=deadline)
    )
    node = node_arcs.get(dcid)
    if node is None:
        raise SourceDocumentNotFound(dcid)

    type_of = node.get("typeOf", ())
    is_dataset = DATASET_TYPE in type_of
    is_provenance = PROVENANCE_TYPE in type_of
    if not is_dataset and not is_provenance:
        raise NotASourceNode(dcid, type_of)

    own_row = (
        catalogue.provenance(dcid)
        if catalogue is not None
        and is_provenance
        and not is_dataset
        and catalogue.is_admitted(dcid)
        else None
    )

    dataset_dcid: str | None
    dataset_arcs: dict[str, tuple[str, ...]] | None
    if is_dataset:
        dataset_dcid = dcid
        dataset_arcs = node
    elif own_row is not None and own_row.dataset is None:
        # A UN agency is `isPartOf` the UNSD Dataset yet catalogued alone; keep the card's shape.
        dataset_dcid, dataset_arcs = None, None
    else:
        dataset_dcid, dataset_arcs = _parent_dataset(
            graph, node.get("isPartOf", ()), deadline=deadline
        )

    source_dcid = publisher_node_of(dataset_arcs, node)

    if dataset_dcid is not None:
        # One hop: a transitive read would mix in other Datasets of the same Source.
        page = graph.node_subjects(
            dataset_dcid,
            property="isPartOf",
            filters={"typeOf": PROVENANCE_TYPE},
            max_results=_MAX_DATASET_CHILDREN,
            deadline=deadline,
        )
        if page.truncated:
            raise TooManyChildProvenances(dataset_dcid)
        children_dcids = [
            child for child in page.dcids if catalogue is None or catalogue.is_admitted(child)
        ]
        if catalogue is not None and not children_dcids:
            raise SourceDocumentNotFound(
                dcid,
                detail=(
                    f"{dcid!r} documents Dataset {dataset_dcid!r}, which has no Provenance "
                    "child this deployment admits"
                ),
            )
    else:
        children_dcids = [dcid]
    sole_child = children_dcids[0] if len(children_dcids) == 1 else None

    batch_targets = list(
        dict.fromkeys([*([source_dcid] if source_dcid is not None else []), *children_dcids])
    )
    batch_properties = (
        *(PUBLISHER_PROPERTIES if source_dcid is not None else ()),
        *(ROLLUP_PROPERTIES if children_dcids else ()),
        *(SOLE_CHILD_PROPERTIES if sole_child is not None else ()),
        *(DOCUMENT_PROPERTIES if children_dcids else ()),
    )
    batch = (
        without_unresolved(
            graph.node_arcs_many(batch_targets, properties=batch_properties, deadline=deadline)
        )
        if batch_targets
        else {}
    )
    child_properties: dict[str, dict[str, tuple[str, ...]]] = {
        c: (batch.get(c) or {}) for c in children_dcids
    }

    publisher = node_label(batch.get(source_dcid), source_dcid) if source_dcid is not None else None

    name_of_source = (
        own_row.name
        if own_row is not None
        else cited_name(
            dcid,
            node.get("name", ()),
            parent=dataset_dcid,
            parent_names=() if dataset_arcs is None else dataset_arcs.get("name", ()),
        )
    )

    licence = agreed_child_value(child_properties, "licenseType")
    licence_labels = (
        licence_labels_of(
            without_unresolved(
                graph.node_arcs_many([licence], properties=LICENCE_PROPERTIES, deadline=deadline)
            )
        )
        if licence is not None
        else {}
    )
    source, data_commons = (
        _agreed_origin(catalogue, (dcid,) if is_provenance and not is_dataset else children_dcids)
        if catalogue is not None
        else (None, None)
    )
    return _documented(
        dcid,
        name_of_source=name_of_source,
        source=source,
        data_commons=data_commons,
        card=card_facts_of(dataset_arcs, child_properties, licence_labels),
        documentation=source_documentation_of(child_properties, publisher),
        coverage_facts_of=coverage_facts_of,
    )


def _documented(
    dcid: str,
    *,
    name_of_source: str | None,
    source: SourceRef | None,
    data_commons: DataCommons | None,
    card: CardFacts,
    documentation: SourceDocumentation,
    coverage_facts_of: Callable[[tuple[str, ...]], CoverageFacts] | None,
) -> ProvenanceDoc:
    documents = documentation.documents
    issues: list[DocumentIssue] = []
    methodology = read_document(documents, _METHODOLOGY, parse_prose, dcid=dcid, issues=issues)
    data_notes = read_document(documents, _NOTES, parse_notes, dcid=dcid, issues=issues)
    transformation_log = read_document(
        documents, _TRANSFORMATIONS, parse_transformations, dcid=dcid, issues=issues
    )
    version_history = read_document(
        documents, _CHANGELOG, parse_changelog, dcid=dcid, issues=issues
    )

    coverage_facts = (
        coverage_facts_of(documentation.provenances)
        if coverage_facts_of is not None
        else _NO_COVERAGE_FACTS
    )

    doc = ProvenanceDoc(
        dcid=dcid,
        provenances=documentation.provenances,
        name_of_source=name_of_source,
        publisher=documentation.publisher,
        source=source,
        data_commons=data_commons,
        description=card.description,
        source_url=card.source_url,
        source_data_url=documentation.source_data_url,
        citation=documentation.citations.get(dcid, documentation.citation),
        license_type=card.license_type,
        license_url=documentation.license_url,
        update_cadence=card.update_cadence,
        last_update=documentation.last_update,
        next_expected_update=documentation.next_expected_update,
        years_covered=card.years_covered,
        granularity=None,
        currencies=(),
        methodology=methodology,
        data_notes=data_notes or (),
        transformation_log=transformation_log or (),
        version_history=version_history or (),
        document_errors=tuple(issues),
        gaps=(),
    )
    return with_coverage_facts(doc, coverage_facts)


def with_coverage_facts(doc: ProvenanceDoc, facts: CoverageFacts) -> ProvenanceDoc:
    """Recomputes `gaps`, so a kept document can take the facts of the coverage index each response
    reads.
    """
    updated = replace(doc, currencies=facts.currencies, granularity=facts.granularity)
    return replace(
        updated,
        gaps=compute_gaps(
            name_of_source=updated.name_of_source,
            publisher=updated.publisher,
            has_source=updated.source is not None,
            has_data_commons=updated.data_commons is not None,
            description=updated.description,
            source_url=updated.source_url,
            source_data_url=updated.source_data_url,
            citation=updated.citation,
            license_type=updated.license_type,
            license_url=updated.license_url,
            update_cadence=updated.update_cadence,
            last_update=updated.last_update,
            next_expected_update=updated.next_expected_update,
            years_covered=updated.years_covered,
            granularity=updated.granularity,
            has_currencies=bool(updated.currencies),
            methodology=updated.methodology,
            has_data_notes=bool(updated.data_notes),
            has_transformation_log=bool(updated.transformation_log),
            has_version_history=bool(updated.version_history),
        ),
    )


def _agreed_origin(
    catalogue: Catalogue, provenances: Sequence[str]
) -> tuple[SourceRef | None, DataCommons | None]:
    rows = [
        catalogue.provenance(provenance) if catalogue.is_admitted(provenance) else None
        for provenance in provenances
    ]
    admitted = [row for row in rows if row is not None]
    if not admitted or len(admitted) < len(rows):
        return None, None
    sources = {row.source for row in admitted}
    origins = {row.data_commons for row in admitted}
    return (
        sources.pop() if len(sources) == 1 else None,
        origins.pop() if len(origins) == 1 else None,
    )


# No source in this reader. Capabilities publishes this list.
UNCONDITIONAL_GAPS: tuple[str, ...] = (
    "scope_and_units.countries",
    "usage.api_access",
    "usage.python",
)


def compute_gaps(
    *,
    name_of_source: str | None,
    publisher: str | None,
    has_source: bool,
    has_data_commons: bool,
    description: str | None,
    source_url: str | None,
    source_data_url: str | None,
    citation: str | None,
    license_type: str | None,
    license_url: str | None,
    update_cadence: str | None,
    last_update: str | None,
    next_expected_update: str | None,
    years_covered: str | None,
    granularity: str | None,
    has_currencies: bool,
    methodology: str | None,
    has_data_notes: bool,
    has_transformation_log: bool,
    has_version_history: bool,
) -> tuple[str, ...]:
    """Every empty member path, in the consuming spec's declaration order."""
    ordered: tuple[tuple[str, bool], ...] = (
        ("details.name_of_source", name_of_source is None),
        ("details.publisher", publisher is None),
        ("details.source", not has_source),
        ("details.data_commons", not has_data_commons),
        ("details.description", description is None),
        ("details.source_url", source_url is None),
        ("details.source_data_url", source_data_url is None),
        ("details.citation", citation is None),
        ("license.type", license_type is None),
        ("license.url", license_url is None),
        ("license.update_cadence", update_cadence is None),
        ("license.last_update", last_update is None),
        ("license.next_expected_update", next_expected_update is None),
        ("scope_and_units.countries", True),
        ("scope_and_units.years_covered", years_covered is None),
        ("scope_and_units.granularity", granularity is None),
        ("scope_and_units.currencies", not has_currencies),
        ("methodology.description", methodology is None),
        ("data_notes", not has_data_notes),
        ("usage.api_access", True),
        ("usage.python", True),
        ("transformation_log", not has_transformation_log),
        ("version_history", not has_version_history),
    )
    # Keep `UNCONDITIONAL_GAPS` paths aligned with this spec-order table.
    return tuple(path for path, empty in ordered if empty)


# `typeOf` says whether `isPartOf` names a Dataset (of a Provenance) or a Source (of a Dataset).
CITATION_NODE_PROPERTIES: tuple[str, ...] = (
    "typeOf",
    "name",
    "url",
    "isPartOf",
    "licenseType",
    "license",
)

# For `isPartOf` parents and `licenseType` nodes.
CITATION_LINKED_PROPERTIES: tuple[str, ...] = ("typeOf", "name", "url")


@dataclass(frozen=True)
class SourceCitation:
    """The citation of one provenance.

    `documentation_read_failed` is set only when its graph read failed, which a later read can
    change. A provenance nothing documents stays so until the catalogue or graph changes.
    """

    dcid: str
    name: str | None
    url: str | None
    licence: str | None
    source: SourceRef | None = None
    data_commons: DataCommons | None = None
    licence_type: str | None = None
    licence_url: str | None = None
    documentation: ProvenanceDoc | None = None
    documentation_read_failed: bool = False


PROVENANCE_NAME_PROPERTIES: tuple[str, ...] = ("name", "typeOf", "isPartOf")


def cited_name(
    dcid: str, names: Sequence[str], *, parent: str | None, parent_names: Sequence[str]
) -> str | None:
    """The parent Dataset's name, else the node's."""
    named_parent = display_name(tuple(parent_names), parent) if parent is not None else None
    return named_parent or display_name(tuple(names), dcid)


def unnamed_provenances(dcids: Sequence[str], *, catalogue: Catalogue) -> list[str]:
    """Those neither a declared composite nor a row of `catalogue`, which `provenance_names` reads."""
    return [
        dcid
        for dcid in dict.fromkeys(dcids)
        if dcid not in DECLARED_COMPOSITES and catalogue.provenance(dcid) is None
    ]


def listed_names(dcids: Iterable[str], *, catalogue: Catalogue) -> dict[str, str]:
    names: dict[str, str] = {}
    for dcid in dict.fromkeys(dcids):
        if (composite := DECLARED_COMPOSITES.get(dcid)) is not None:
            names[dcid] = composite.label
        elif (row := catalogue.provenance(dcid)) is not None:
            names[dcid] = row.name
    return names


def provenance_names(
    graph: ProvenanceNameReader,
    dcids: Sequence[str],
    *,
    catalogue: Catalogue,
    deadline: float | None,
    unlisted: Sequence[str] | None = None,
) -> tuple[dict[str, str], GraphReadError | None]:
    """The name a citation gives each provenance, and the error a failed graph read was lost to.

    A base provenance's graph `name` is its import's, such as `WHO_GHO`, so its parent Dataset's
    name is taken. A failed read is logged and returned with the names that need no read. A dcid
    with no name is absent.
    """
    if unlisted is None:
        unlisted = unnamed_provenances(dcids, catalogue=catalogue)
    names = listed_names(dcids, catalogue=catalogue)
    if not unlisted:
        return names, None
    try:
        targets = graph.node_arc_targets_many(
            unlisted, properties=PROVENANCE_NAME_PROPERTIES, deadline=deadline
        )
    except GraphReadError as exc:
        logger.warning(
            "Provenance name read failed for %d provenances the catalogue does not list; "
            "naming the others alone",
            len(unlisted),
            exc_info=True,
        )
        return names, exc
    for dcid in unlisted:
        node = targets.get(dcid)
        if node is None:
            continue
        parent = (
            None
            if DATASET_TYPE in (target.value for target in node.get("typeOf", ()))
            else next(
                (target for target in node.get("isPartOf", ()) if DATASET_TYPE in target.types),
                None,
            )
        )
        name = cited_name(
            dcid,
            tuple(target.value for target in node.get("name", ())),
            parent=None if parent is None else parent.value,
            parent_names=() if parent is None or parent.name is None else (parent.name,),
        )
        if name is not None:
            names[dcid] = name
    return names, None


def read_source_citations(
    graph: ProvenanceGraphReader,
    dcids: Sequence[str],
    *,
    catalogue: Catalogue,
    deadline: float | None = None,
    documented: bool = False,
    coverage_facts_of: Callable[[tuple[str, ...]], CoverageFacts] | None = None,
) -> dict[str, SourceCitation]:
    """One citation per distinct dcid the catalogue lists or the graph has, in first-seen order.

    A listed dcid reads nothing. Others, such as one newer than the loaded catalogue, are read from
    the graph; a declared dataset takes the source, Data Commons and licence its members share.

    - `name`: the parent Dataset's, else the node's, as for `read_provenance_doc`.
    - `url`: the node's before the publication's, as the Dataset's may 404.
    - licence: the node's `licenseType` and `license`, each only when it asserts exactly one.

    `documented` adds each dcid's document; a citation stands whatever that read finds.
    """
    unique = list(dict.fromkeys(dcids))
    rows = {dcid: row for dcid in unique if (row := catalogue.provenance(dcid)) is not None}
    read = _read_unlisted_citations(
        graph, [dcid for dcid in unique if dcid not in rows], deadline=deadline
    )
    citations: dict[str, SourceCitation] = {}
    for dcid in unique:
        row = rows.get(dcid)
        if row is not None:
            citations[dcid] = _catalogued_citation(
                row,
                catalogue=catalogue,
                documented=documented,
                coverage_facts_of=coverage_facts_of,
            )
            continue
        citation = read.get(dcid)
        if citation is None:
            continue
        if (origin := dataset_origin(dcid, catalogue=catalogue)) is not None:
            citation = replace(citation, source=origin[0], data_commons=origin[1])
        unlicensed = (citation.licence, citation.licence_type, citation.licence_url) == (
            None,
            None,
            None,
        )
        if unlicensed and (licence := row_licence(dcid, catalogue=catalogue)) is not None:
            citation = replace(
                citation,
                licence=licence.label,
                licence_type=licence.type,
                licence_url=licence.url,
            )
        if documented:
            documentation, failed = _read_citation_documentation(
                graph,
                dcid,
                catalogue=catalogue,
                deadline=deadline,
                coverage_facts_of=coverage_facts_of,
            )
            citation = replace(
                citation, documentation=documentation, documentation_read_failed=failed
            )
        citations[dcid] = citation
    return citations


def _catalogued_citation(
    row: ProvenanceRow,
    *,
    catalogue: Catalogue,
    documented: bool,
    coverage_facts_of: Callable[[tuple[str, ...]], CoverageFacts] | None,
) -> SourceCitation:
    return SourceCitation(
        dcid=row.id,
        name=row.name,
        url=row.url,
        licence=row.licence.label,
        source=row.source,
        data_commons=row.data_commons,
        licence_type=row.licence.type,
        licence_url=row.licence.url,
        documentation=(
            _catalogued_documentation(row, catalogue=catalogue, coverage_facts_of=coverage_facts_of)
            if documented
            else None
        ),
    )


def _catalogued_documentation(
    row: ProvenanceRow,
    *,
    catalogue: Catalogue,
    coverage_facts_of: Callable[[tuple[str, ...]], CoverageFacts] | None,
) -> ProvenanceDoc | None:
    """`None` when the catalogue lacks the facts, as for a UN row from a build that stored none."""
    ref = entry_ref(row)
    card = catalogue.dataset_facts(ref)
    documentation = catalogue.source_documentation(ref)
    if card is None or documentation is None or row.id not in documentation.provenances:
        return None
    return _documented(
        row.id,
        name_of_source=row.name,
        source=row.source,
        data_commons=row.data_commons,
        card=card,
        documentation=documentation,
        coverage_facts_of=coverage_facts_of,
    )


def _read_unlisted_citations(
    graph: NodeArcsReader, dcids: Sequence[str], *, deadline: float | None
) -> dict[str, SourceCitation]:
    if not dcids:
        return {}
    nodes = without_unresolved(
        graph.node_arcs_many(dcids, properties=CITATION_NODE_PROPERTIES, deadline=deadline)
    )
    held = {dcid: node for dcid in dcids if (node := nodes.get(dcid)) is not None}
    parent_dcids = [
        parent
        for node in held.values()
        if DATASET_TYPE not in node.get("typeOf", ())
        for parent in node.get("isPartOf", ())
    ]
    licence_dcids = [
        licence for node in held.values() if (licence := _sole(node.get("licenseType", ())))
    ]
    linked_dcids = list(dict.fromkeys([*parent_dcids, *licence_dcids]))
    linked = (
        without_unresolved(
            graph.node_arcs_many(
                linked_dcids, properties=CITATION_LINKED_PROPERTIES, deadline=deadline
            )
        )
        if linked_dcids
        else {}
    )
    licence_labels = licence_labels_of({licence: linked.get(licence) for licence in licence_dcids})

    citations: dict[str, SourceCitation] = {}
    for dcid, node in held.items():
        licence = licence_of(node, licence_labels)
        parent, parent_arcs = (
            (None, None)
            if DATASET_TYPE in node.get("typeOf", ())
            else first_dataset_parent(node.get("isPartOf", ()), linked)
        )
        publication_arcs = parent_arcs or node
        citations[dcid] = SourceCitation(
            dcid=dcid,
            name=cited_name(
                dcid,
                node.get("name", ()),
                parent=parent,
                parent_names=() if parent_arcs is None else parent_arcs.get("name", ()),
            ),
            url=_first(node.get("url", ())) or _first(publication_arcs.get("url", ())),
            licence=licence.label,
            licence_type=licence.type,
            licence_url=licence.url,
        )
    return citations


def _sole(values: tuple[str, ...]) -> str | None:
    return values[0] if len(values) == 1 else None


def _read_citation_documentation(
    graph: ProvenanceGraphReader,
    dcid: str,
    *,
    catalogue: Catalogue,
    deadline: float | None,
    coverage_facts_of: Callable[[tuple[str, ...]], CoverageFacts] | None,
) -> tuple[ProvenanceDoc | None, bool]:
    """The document, and whether the read failed.

    A dcid with nothing to document is not a failure. A `GraphReadError`, deadline included, is one.
    Other errors, `GraphCapExceededError` included, propagate.
    """
    try:
        documentation = read_provenance_doc(
            graph,
            dcid,
            deadline=deadline,
            catalogue=catalogue,
            coverage_facts_of=coverage_facts_of,
        )
    except (SourceDocumentNotFound, NotASourceNode, TooManyChildProvenances) as exc:
        logger.info("Source %s has no documentation to cite: %s", dcid, exc)
        return None, False
    except GraphReadError:
        logger.warning(
            "Source documentation read failed for %s; citing it without documentation",
            dcid,
            exc_info=True,
        )
        return None, True
    return documentation, False
