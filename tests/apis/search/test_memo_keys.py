"""What changes the answer shared between Search processes."""

from __future__ import annotations

from dataclasses import replace

import pytest

from dfo_apis.search.runtime import config
from dfo_apis.stores.specs.issued import IdentityVersion, admitting
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from search.engine import memo_keys
from search.engine.memo_keys import memo_key, memo_scope
from tests.apis.search.test_response_cache_keys import _scope
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import restrictive_catalogue


def _key(
    scope: dict,
    *,
    query: str = "GDP in Kenya",
    day: str | None = None,
    route: bool = False,
    identity_version: IdentityVersion = "spec1",
) -> str:
    material = memo_scope(scope, route=route, identity_version=identity_version)
    assert material is not None
    return memo_key(scope=material, query=query, as_of=day)


def test_memo_separates_identity_versions_and_rule_changes(monkeypatch) -> None:
    legacy = _key(_scope())
    monkeypatch.setattr(memo_keys, "rules_digest", lambda: "first")
    with admitting(2):
        first = _key(_scope(), identity_version=2)
        monkeypatch.setattr(memo_keys, "rules_digest", lambda: "extended")
        assert len({legacy, first, _key(_scope(), identity_version=2)}) == 3


def test_memo_separates_answers_stored_with_and_without_definition_rows() -> None:
    assert _key(_scope(definition_rows=True)) != _key(_scope(definition_rows=False))


def test_undated_answer_survives_new_image_day_and_equivalent_release() -> None:
    first = _key(_scope())
    assert len(bytes.fromhex(first)) == 32
    release = current_release()
    manifest = replace(release.manifest, dc_serving_revision="other")
    with bound_release(replace(release, loaded=replace(release.loaded, manifest=manifest))):
        assert current_release().release_id != release.release_id
        assert first == _key(
            _scope(
                build_commit="other",
                today="2026-09-21",
                coverage_stamp="other",
                seed=2,
            ),
            query="  \uff27\uff24\uff30   in  Kenya ",
        )


@pytest.mark.parametrize("view", ["code_and_measure_index", "origin", "coverage", "entities"])
def test_changed_view_invalidates_an_answer(view: str) -> None:
    release = current_release()
    assert view in release.inputs
    first = _key(_scope())
    with bound_release(replace(release, inputs={**release.inputs, view: "new"})):
        assert first != _key(_scope())
    with bound_release(replace(release, unkeyed=(view,))):
        assert memo_scope(_scope(), route=False, identity_version="spec1") is None


def test_catalogue_content_survives_republication() -> None:
    catalogue = restrictive_catalogue()

    def held(build: str, digest: str) -> str:
        manifest = replace(catalogue.manifest, build_id=build, file_sha256={"variables": digest})
        with bound_catalogue(replace(catalogue, manifest=manifest)):
            return _key(_scope(origin_catalogue=build))

    assert held("first", "a") == held("second", "a")
    assert held("first", "a") != held("first", "b")


def test_reader_route_date_and_model_keys_are_distinct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = _scope()
    first = _key(scope)
    assert (
        len(
            {
                first,
                _key(scope, query="gdp in Kenya"),
                _key({**scope, "reader": "parser:a"}),
                _key({**scope, "reader": "parser:b"}),
                _key(scope, day="2026-09-20"),
                _key(scope, day="2026-09-21"),
                _key(scope, route=True),
                _key(_scope(binder="jev")),
                _key(_scope(model="other")),
                _key(_scope(engine_model="other")),
                _key(_scope(move_decision_model="other")),
                _key(_scope(stated_word_bar=0.6)),
                _key(_scope(conversion_catalogue="other")),
            }
        )
        == 13
    )
    with monkeypatch.context() as patch:
        patch.setattr(config.settings(), "bind_top_k", 99)
        assert _key(scope) != first
    monkeypatch.setattr(memo_keys, "ANSWER_VERSION", memo_keys.ANSWER_VERSION + 1)
    assert _key(scope) != first


def test_mixer_and_clock_change_independently_of_the_bound_views():
    first = _key(_scope())
    assert first != _key(_scope(graph_generation="gen-b"))
    assert first != _key(_scope(today="2027-01-01"))
    assert first == _key(_scope(graph_generation="gen-a@other-build"))


def test_stage_policy_and_postprocessing_move_keys_without_a_version_bump(monkeypatch, tmp_path):
    module = tmp_path / "postprocess.py"
    module.write_text("def choose(values): return values[0]")
    monkeypatch.setattr(memo_keys, "engine_digest", lambda: memo_keys._source_digest((tmp_path,)))
    first = _key(_scope())
    module.write_text("def choose(values): return values[-1]")
    changed = _key(_scope())
    assert first != changed
    monkeypatch.setitem(memo_keys.STAGE_THINKING_LEVELS, "extract", "high")
    assert _key(_scope()) != changed


def test_registry_only_change_invalidates_answer(tmp_path):
    registry = tmp_path / "equivalent_series.json"
    registry.write_text('{"currency":"USD"}')
    first = memo_keys._source_digest((tmp_path,))
    registry.write_text('{"currency":"EUR"}')
    assert first != memo_keys._source_digest((tmp_path,))


@pytest.mark.parametrize("field", ["model", "engine_model", "move_decision_model"])
def test_answer_follows_model_pins(field):
    assert _key(_scope()) != _key(_scope(**{field: "different-pin"}))
    assert (
        memo_scope(_scope(**{field: "gemini-flash-latest"}), route=False, identity_version="spec1")
        is None
    )


@pytest.mark.parametrize("field", ["parser_service_model", "parser_fallback_model"])
def test_a_floating_reader_alias_is_never_shared(monkeypatch, field):
    monkeypatch.setattr(config.settings(), field, "reader-latest")
    assert memo_scope(_scope(), route=False, identity_version="spec1") is None


def test_memo_scope_uses_explicit_version_independent_of_ambient_context() -> None:
    scope = _scope()
    with admitting("spec1"):
        v1 = memo_scope(scope, route=False, identity_version="spec1")
        v2 = memo_scope(scope, route=False, identity_version=2)
    with admitting(2):
        assert memo_scope(scope, route=False, identity_version="spec1") == v1
        assert memo_scope(scope, route=False, identity_version=2) == v2
    assert v1 is not None and v2 is not None
    assert "identity" not in v1
    assert v2["identity"]["version"] == 2
