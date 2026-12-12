# Seams for an offline dataset build

For the rebuild-determinism experiment (E2). Everything below runs offline today, with no Postgres, no graph and no SDMX.

## The one recorded case

- Fixture: `tests/fixtures/mint_live_parity_count_person_rural.json`. Its `_comment` dates it to the dev graph and SDMX on 2026-10-04: the indicator `Count_Person_Rural`, its arcs and labels, and its facets with every point at `country/KEN` (3 facets) and `country/GHA` (1 facet).
- Upstream doubles built from it: `_recorded_upstream()` in `tests/observations/test_mint_live_parity.py:581`. It returns an `_Upstream` (line 183) whose `materialise_graph()` (line 279) is a `FakeMintGraphReader`, whose `sdmx()` (line 369) is an httpx-backed `RateTableServer` client serving the recorded rows, and whose `coverage()` (line 379) is a `FakeCoverageService`.
- Entry function: `_mint_and_read_frozen(upstream, spec)` (line 475). It builds the Datasets app with in-memory stores through `tests.datasets_api._app_factories.make_client` (line 213 of that file) and posts the definition to `POST /api/datasets`. The route runs `serve_definition`, which calls `build_version` (`src/datasets_api/serve.py:958`), which mints the version id with `mint_version_from_chunks` (`packages/dfo-data-tools/src/materialise/content_version.py:48`). The response has `content_version`.
- The definition it mints comes from `_resolve_live(upstream)` (line 443), an offline `resolve_variable` over the same doubles.

## Command

```bash
cd /home/user/apis
.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/observations/test_mint_live_parity.py -k recorded-count-person-rural
```

Measured here: 1 passed in 5.7 s.

## How E2 can build twice from the same inputs

The app needs the session graph release, catalogue and offline graph base that `tests/conftest.py` binds, so the build has to run under that conftest. Two ways without a source edit:

1. A pytest plugin loaded with `-p` (as `capture_plugin.py` in this directory does) that wraps `tests.observations.test_mint_live_parity._mint_and_read_frozen` and records `minted.json()["content_version"]` and the frozen observations body. Run the selection above twice, with two `PYTHONHASHSEED` values, and compare.
2. Inside one process, call `_mint_and_read_frozen(_recorded_upstream(), spec)` twice. Each call builds new `FakeVersionRecordDatasetStore` and `FakeDatasetStore` objects, so the second build is a real rebuild and not a head hit.

## What is missing

- Only one case is recorded from live upstream. The other twelve cases in the same test are hand-built upstreams (`_THREE_PLACES`, `_RECORDED_A` and so on), useful for determinism but not recorded bytes.
- No recorder writes this fixture shape. No script in `scripts/` and nothing in `tests/fixtures/record.py` writes this file, and `record.py` records the Search engine's reads only, not the Datasets build's materialise graph and SDMX reads.
- The build reads the bound code index and origin catalogue from the session release (`tests/conftest.py`), not from recorded data. A release id therefore enters the build only through those fixtures.
- `tests/fixtures/download_mints/manifests.json` lists 8 further recorded mints (coverage rows and facts) as expected outputs for `tests/engine/test_download_mint_contract.py`. That test plans the read and runs no build.
