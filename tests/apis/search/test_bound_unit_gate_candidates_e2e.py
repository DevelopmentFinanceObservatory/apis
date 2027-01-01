"""The candidates path's bound-unit gate decides from each candidate's read plan."""

from __future__ import annotations

import pytest

from dfo_data_tools.materialise.vocabulary.errors import UpstreamVersionChangedError
from search.engine.region import candidate_unit_election as candidate_unit_election_module
from search.engine.region.observations import dispatch as dispatch_module
from search.engine.region.observations import fetch as fetch_module
from tests.apis.search.test_facet_unit_gate_multi_statvar import (
    SV_A,
    SV_B,
    SV_C,
    SetPlusAltBindLLM,
    obs_facet,
    run,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _three_way_obs() -> dict:
    return {
        f"{SV_A}|country/KEN": [obs_facet(unit="CurrencyUSD", value=10.0)],
        f"{SV_B}|country/KEN": [obs_facet(unit="CurrencyUSD", value=20.0)],
        f"{SV_C}|country/KEN": [obs_facet(unit="CurrencyUSD", value=20.0)],
    }


def _three_way(**kwargs):
    return run(
        obs=_three_way_obs(),
        unit_text="US dollars",
        llm=SetPlusAltBindLLM(),
        also_plausible_svs=[SV_C],
        **kwargs,
    )


def _spec_svs(result) -> set[frozenset[str]]:
    return {frozenset(sv.ref.ref for sv in s.resolved.members) for s in result.specs}


def test_the_candidates_gate_reads_no_preview(monkeypatch):
    def _no_read(*args, **kwargs):
        raise AssertionError("the bound-unit gate must not read observations")

    monkeypatch.setattr(dispatch_module, "_build_observations", _no_read)
    result = _three_way()

    assert result.status == "candidates", result
    assert _spec_svs(result) == {frozenset({SV_A, SV_B}), frozenset({SV_C})}


def test_a_preview_read_timeout_leaves_both_candidates_admitted(monkeypatch):
    def _times_out(*args, **kwargs):
        raise TimeoutError("simulated shared-deadline crossing")

    monkeypatch.setattr(fetch_module, "materialise_preview", _times_out)
    result = _three_way()

    assert result.status == "candidates", result
    assert _spec_svs(result) == {frozenset({SV_A, SV_B}), frozenset({SV_C})}


def test_an_oversized_preview_leaves_both_candidates_admitted(search_settings):
    """The elected SET group has two pairs, over the cap of 1."""
    search_settings(obs_preview_max_pairs=1)
    result = _three_way()

    assert result.status == "candidates", result
    assert result.unsupported is None
    assert _spec_svs(result) == {frozenset({SV_A, SV_B}), frozenset({SV_C})}


def test_unestablished_candidate_election_fails_the_request(monkeypatch):
    def _raise(*args, **kwargs):
        raise UpstreamVersionChangedError("rate table changed version during its load")

    monkeypatch.setattr(candidate_unit_election_module, "decide_spec_unit", _raise)
    with pytest.raises(UpstreamVersionChangedError):
        run(
            obs=_three_way_obs(),
            unit_text="US dollars",
            llm=SetPlusAltBindLLM(),
            also_plausible_svs=[SV_C],
        )


def test_an_empty_read_leaves_the_candidate_admitted():
    """SV_B's elected USD read would return no rows, but the coverage index has its facet."""
    obs = _three_way_obs()
    result = run(
        obs=obs,
        unit_text="US dollars",
        llm=SetPlusAltBindLLM(),
        also_plausible_svs=[SV_C],
        sdmx_obs={key: facets for key, facets in obs.items() if not key.startswith(SV_B)},
    )

    assert result.status == "candidates", result
    assert _spec_svs(result) == {frozenset({SV_A, SV_B}), frozenset({SV_C})}
