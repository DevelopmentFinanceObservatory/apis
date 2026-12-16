"""The ``dfo_apis.search.resolve`` package.

This package re-exports nothing: import each name from the submodule that defines
it. Its submodules handle matching, grounding, observations, candidates, and
resubmission.

The root omits ``materialise_preview``, which tests patch in
``observations.fetch``. A root alias would let a stale patch succeed without
changing the global the fetch reads. The preview caps live in
``dfo_apis.search.runtime.observation_settings.ObservationSettings``, which tests replace through the
``search_settings`` fixture.
"""
