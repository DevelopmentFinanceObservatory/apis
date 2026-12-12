"""Checks which catalogue and policy inputs change the presentation capability version."""

from __future__ import annotations

import dataclasses
from contextvars import copy_context

import pytest

from dfo_apis.presentation import version
from dfo_apis.presentation.wire.routes import COMPONENT_PATH
from dfo_data_tools.assembler.catalogue import CatalogueRelease, limits


def test_adding_a_constraint_id_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    template = release.constraints[0]
    new_constraint = dataclasses.replace(
        template, constraint_id=template.constraint_id + "_perturbed"
    )
    perturbed_release = dataclasses.replace(
        release, constraints=(*release.constraints, new_constraint)
    )

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


def test_catalog_version_change_alone_does_not_move_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    perturbed_release = dataclasses.replace(
        release, catalog_version=release.catalog_version + "-mutated"
    )

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed == baseline


def test_component_schema_title_property_removal_moves_the_token(release: CatalogueRelease):
    """Removing a member's `title` property changes its schema and capability token."""
    baseline = version.compute_presentation_capability_version(release=release)
    member, schema = next(iter(sorted(release.component_schemas.items())))
    mutated_properties = dict(schema["properties"])
    del mutated_properties["title"]
    mutated_schemas = dict(release.component_schemas)
    mutated_schemas[member] = {**schema, "properties": mutated_properties}
    perturbed_release = dataclasses.replace(release, component_schemas=mutated_schemas)

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


def test_component_schema_property_type_change_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    member, schema = next(iter(sorted(release.component_schemas.items())))
    mutated_properties = dict(schema["properties"])
    mutated_properties["series"] = {**mutated_properties["series"], "type": "object"}
    mutated_schemas = dict(release.component_schemas)
    mutated_schemas[member] = {**schema, "properties": mutated_properties}
    perturbed_release = dataclasses.replace(release, component_schemas=mutated_schemas)

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


def test_component_schema_required_list_change_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    member, schema = next(iter(sorted(release.component_schemas.items())))
    mutated_schemas = dict(release.component_schemas)
    mutated_schemas[member] = {**schema, "required": [*schema["required"], "_perturbed"]}
    perturbed_release = dataclasses.replace(release, component_schemas=mutated_schemas)

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


def test_intent_grammar_change_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    member, schema = next(iter(sorted(release.intent_schemas.items())))
    mutated_schemas = dict(release.intent_schemas)
    mutated_schemas[member] = {**schema, "title": "mutated"}
    perturbed_release = dataclasses.replace(release, intent_schemas=mutated_schemas)

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


def test_chart_limit_change_moves_the_token(
    release: CatalogueRelease, monkeypatch: pytest.MonkeyPatch
):
    baseline = version.compute_presentation_capability_version(release=release)
    raised = limits.COMPONENT_SERIES_LIMIT._replace(cap=limits.COMPONENT_SERIES_LIMIT.cap + 1)
    monkeypatch.setattr(limits, "COMPONENT_SERIES_LIMIT", raised)

    perturbed = version.compute_presentation_capability_version(release=release)

    assert perturbed != baseline


def test_retry_mode_change_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    mutated_retry_modes = dict(version.CODE_RETRY_MODE)
    code = next(iter(sorted(mutated_retry_modes)))
    mutated_retry_modes[code] = (
        "do_not_retry" if mutated_retry_modes[code] != "do_not_retry" else "retry_after_delay"
    )

    perturbed = version.compute_presentation_capability_version(
        release=release, retry_modes=mutated_retry_modes
    )

    assert perturbed != baseline


def test_code_catalogue_title_change_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    code, (title, detail) = next(iter(sorted(version.PRESENTATION_CODE_CATALOGUE.items())))
    mutated_catalogue = dict(version.PRESENTATION_CODE_CATALOGUE)
    mutated_catalogue[code] = (title + " (mutated)", detail)

    perturbed = version.compute_presentation_capability_version(
        release=release, code_catalogue=mutated_catalogue
    )

    assert perturbed != baseline


def test_frame_unavailable_outcome_change_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    mutated_outcome = dict(version.FRAME_UNAVAILABLE_OUTCOME)
    reason = next(iter(sorted(mutated_outcome)))
    mutated_outcome[reason] = mutated_outcome[reason]._replace(
        retryable=not mutated_outcome[reason].retryable
    )

    perturbed = version.compute_presentation_capability_version(
        release=release, frame_unavailable_outcome=mutated_outcome
    )

    assert perturbed != baseline


def test_the_hashed_refusal_exemplar_renders_a_cause():
    exemplars = copy_context().run(
        version._render_refusal_exemplars,
        version.PRESENTATION_CODE_CATALOGUE,
        version.CODE_RETRY_MODE,
    )

    assert "cause" in next(iter(exemplars.values()))


def test_bare_spec_outcome_change_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    code, retryable = version.NEWEST_NOT_READY_OUTCOME

    perturbed = version.compute_presentation_capability_version(
        release=release, newest_not_ready_outcome=(code, not retryable)
    )

    assert perturbed != baseline


def test_a_registry_status_change_on_any_endpoint_moves_the_token(release: CatalogueRelease):
    """A pin bump that changes what the render routes serve moves the token."""
    baseline = version.compute_presentation_capability_version(release=release)
    statuses = {endpoint: dict(codes) for endpoint, codes in version.PRESENTATION_STATUSES.items()}
    statuses["presentation.render"]["frame_unavailable"] = (410,)

    perturbed = version.compute_presentation_capability_version(
        release=release, registry_statuses=statuses
    )

    assert perturbed != baseline


def test_a_route_bound_to_another_endpoint_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    rebound = {**version.ROUTE_ENDPOINTS, ("GET", COMPONENT_PATH): "presentation.write"}

    perturbed = version.compute_presentation_capability_version(
        release=release, route_endpoints=rebound
    )

    assert perturbed != baseline


def test_a_change_to_the_replay_rule_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)

    perturbed = version.compute_presentation_capability_version(
        release=release, replay_modes=frozenset({"retry_after_delay"})
    )

    assert perturbed != baseline


def test_presentation_capability_version_is_pres_prefixed_and_deterministic(
    release: CatalogueRelease,
):
    computed = version.compute_presentation_capability_version(release=release)
    assert computed.startswith("pres_")
    assert computed == version.compute_presentation_capability_version(release=release)


def test_envelope_schema_change_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    mutated_schema = {**release.envelope_schema, "title": "mutated"}
    perturbed_release = dataclasses.replace(release, envelope_schema=mutated_schema)

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


def test_formatter_profile_change_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    mutated_profile = {**release.formatter_profile, "_test_perturbation": "mutated"}
    perturbed_release = dataclasses.replace(release, formatter_profile=mutated_profile)

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


def test_encoding_classes_change_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    field = next(iter(sorted(release.encoding_classes)))
    mutated_classes = {
        **release.encoding_classes,
        field: release.encoding_classes[field] + "_mutated",
    }
    perturbed_release = dataclasses.replace(release, encoding_classes=mutated_classes)

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


def test_grammar_members_change_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    perturbed_release = dataclasses.replace(
        release, grammar_members=(*release.grammar_members, "perturbed_member")
    )

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


def test_constraint_retargeted_to_component_types_moves_the_token(release: CatalogueRelease):
    baseline = version.compute_presentation_capability_version(release=release)
    template = release.constraints[0]
    retargeted = dataclasses.replace(
        template, encoding_classes=(), component_types=template.encoding_classes
    )
    perturbed_release = dataclasses.replace(
        release, constraints=(retargeted, *release.constraints[1:])
    )

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


def test_retry_mode_change_for_a_platform_code_moves_the_token(release: CatalogueRelease):
    """`timeout` is a platform code outside `PRESENTATION_CODE_CATALOGUE`, so
    flipping it reaches the hash only through the release document's own
    `retry_modes` field: the `retry_modes` parameter passed to
    `compute_presentation_capability_version` is threaded straight into
    that field."""
    baseline = version.compute_presentation_capability_version(release=release)
    mutated_retry_modes = dict(version.CODE_RETRY_MODE)
    mutated_retry_modes["timeout"] = "correct_and_retry"

    perturbed = version.compute_presentation_capability_version(
        release=release, retry_modes=mutated_retry_modes
    )

    assert perturbed != baseline


def test_component_schema_description_reword_moves_the_token(release: CatalogueRelease):
    """/api/presentation/release serves each component schema's own
    `description` whole, so a reword is client-observable and must move
    the token through the release document input."""
    baseline = version.compute_presentation_capability_version(release=release)
    member, schema = next(iter(sorted(release.component_schemas.items())))
    mutated_schemas = dict(release.component_schemas)
    mutated_schemas[member] = {**schema, "description": "a reworded description"}
    perturbed_release = dataclasses.replace(release, component_schemas=mutated_schemas)

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


def test_component_schema_nested_description_reword_moves_the_token(
    release: CatalogueRelease,
):
    """A `description` annotation on a property's own schema object, not
    just on the member schema's own top level, reaches the release
    document whole and so moves the token too."""
    baseline = version.compute_presentation_capability_version(release=release)
    member, schema = next(iter(sorted(release.component_schemas.items())))
    mutated_properties = dict(schema["properties"])
    mutated_properties["category_axis"] = {
        **mutated_properties["category_axis"],
        "description": "a reworded description",
    }
    mutated_schemas = dict(release.component_schemas)
    mutated_schemas[member] = {**schema, "properties": mutated_properties}
    perturbed_release = dataclasses.replace(release, component_schemas=mutated_schemas)

    perturbed = version.compute_presentation_capability_version(release=perturbed_release)

    assert perturbed != baseline


@pytest.mark.parametrize(
    ("code", "mode"),
    [
        pytest.param("allowance_exhausted", "do_not_retry", id="stated-mode"),
        pytest.param("resource_exhausted", "do_not_retry", id="limit-mode"),
    ],
)
def test_a_change_to_the_occurrence_retry_mode_rule_moves_the_token(
    release: CatalogueRelease, monkeypatch: pytest.MonkeyPatch, code: str, mode: str
):
    """The `retry_mode` a refusal states is hashed (`retry_mode_table`), so changing the rule
    moves the token though the release's headline `retry_modes` stay as they were."""
    import dfo_apis.presentation.wire.refusals as refusals

    baseline = version.compute_presentation_capability_version(release=release)
    monkeypatch.setattr(refusals, "_STATED_MODES", {**refusals._STATED_MODES, code: mode})

    assert version.compute_presentation_capability_version(release=release) != baseline


def test_a_rule_change_seen_only_on_retryable_occurrences_moves_the_token(
    release: CatalogueRelease, monkeypatch: pytest.MonkeyPatch
):
    """The hashed table covers retryable occurrences as well, where `frame_unavailable`'s
    refresh mode holds."""
    import dfo_apis.presentation.wire.refusals as refusals

    baseline = version.compute_presentation_capability_version(release=release)
    rule = refusals.retry_mode
    monkeypatch.setattr(
        refusals,
        "retry_mode",
        lambda spec, *, stored_intent: (
            "do_not_retry" if spec.retryable else rule(spec, stored_intent=stored_intent)
        ),
    )

    assert version.compute_presentation_capability_version(release=release) != baseline
