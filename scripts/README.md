# Scripts

The scripts a person runs by hand. Each script's `--help` or module docstring (for SQL and shell, its header comment) has the rest. Scripts that only CI, the image build or another script runs are left out.

| Script                                              | When to run it                                               | Credentials and inputs                              |
| --------------------------------------------------- | ------------------------------------------------------------ | --------------------------------------------------- |
| `eval_corpus.py` (`just corpus-check`)              | Before committing a corpus change                            | `SEARCH_GRAPH_BASE` set, any value                  |
| `eval_paired.py` (`just eval-run`, `eval-paired`)   | To score a running app, or compare head with base            | Graph settings, `GRAPH_RELEASE_URI` (and `BASE_...`) |
| `stage_eval_data.py`                                | To record an eval bank ([corpus](../corpus/README.md))       | Release and catalogue buckets, graph                |
| `harvest_llm_fixtures.py`                           | The offline suite reports a FakeLLM fixture miss             | `GEMINI_API_KEY`                                    |
| `eval_role_direction.py`                            | To compare a flow-direction scanner with the baseline        | None                                                |
| `intake_sheet.py`                                   | A new batch of golden answers arrives                        | None                                                |
| `nightly_trend.py`                                  | To read nightly eval records                                 | Private copy of the records                         |
| `measure_corpus_latency.py`                         | To re-check the corpus's timing claims                       | `GEMINI_API_KEY`, `GRAPH_RELEASE_URI`, Google       |
| `step_zero_journeys.py`                             | To time answers and builds on private dev                    | Google ID token, mode-0600 workload file            |
| `step_zero_weekly.sql`                              | To read weekly latency, once `DFO_REQUEST_METRICS` is on (Terraform input `search_measurement`) | Log Analytics                                       |
| `step_zero_pins.sql`                                | To size referenced and stored files                          | Read-only Datasets snapshot                         |
| `step_one_weekly.sql`                               | To compare revisions of `dfo-v2-apis` under replayed traffic | BigQuery on `v2-fin-observatory`                    |
| `v2_answer_cost.sql`                                | To read answer speed and cost                                | `dfo_logs`, whose sink admits `v2_request`          |
| `correction_rates.sql`                              | To find reading corrections nothing needs                    | `dfo_logs`, whose sink admits `v2_request`          |
| `contract_examples.py`                              | A served answer changes (`--write`, `--check`)               | None                                                |
| `sentence_golden.py --rerender`                     | The sentence renderer's output changes                       | None                                                |
| `sync_v2_openapi.py`                                | After every edit to `contract/v2/openapi.yaml`               | None                                                |
| `identity_assemble.py`, `identity_pilot.py`         | Identity rehearsal ([deploy](../deploy/README.md))           | Private part files                                  |
| `identity_replay.py`, `identity_sdk.py`             | To check identity mappings in replays and in the SDK         | Private snapshot, SDK checkout                      |
| `identity_taxonomy.py`                              | `check-families` names a source ([deploy](../deploy/README.md)) | Release and catalogue buckets                       |
| `series_prices.py`                                  | `--check` at each graph release; rewrite when it fails       | `SEARCH_GRAPH_BASE`, `SEARCH_GRAPH_TOKEN`           |
| `export_graph_entities.py`                          | The region mapping or place classes change                   | `SEARCH_GRAPH_BASE`                                 |
| `export_geo_names.py`                               | resolvekit's geo modules change                              | None                                                |
| `record_rate_tables.py`                             | A rate or deflator source refreshes                          | `SEARCH_GRAPH_BASE`                                 |
| `record_per_n_units.py`                             | To refresh the recorded per-N units                          | `SEARCH_GRAPH_BASE`, Google for `run.app`           |
| `record_world_bank_descriptions.py`                 | To refresh World Bank descriptions (about 10 minutes)        | `SEARCH_GRAPH_BASE`                                 |
| `record_resolver_hit_arcs.py`                       | To refresh the catalogue equivalence recording               | Mixer URL and `SEARCH_GRAPH_TOKEN`                  |
| `record_origin_catalogue_fixture.py`                | A committed catalogue build stops loading                    | None                                                |
| `stage_origin_catalogue_fixture.py`                 | To serve or score against a committed build                  | None                                                |
| `survey_unresolved_arcs.py`                         | To audit the offline snapshot's unresolved arcs              | `SEARCH_GRAPH_BASE`                                 |
| `measure_fold_rss.py`                               | A fold or its memory price changes (measure on Linux)        | None                                                |
| `measure_writer_rss.py`                             | The streaming writers change                                 | None                                                |
| `bench_groupby_codes.py`, `bench_paired.py`         | To time the groupby fold or paired operations                | None                                                |
| `smoke_package_install.sh` (`just smoke`)           | To check the standalone `dfo-data-tools` install             | Package index                                       |
| `local-stack/stack.sh` (`just local-stack`)         | To run [dfo-apis locally](local-stack/README.md)             | Docker                                              |

A `series_prices.py` rewrite keeps the `[[known_wrong]]` entries, so remove by hand those the check says now agree, and run the check again when the World Bank gave no answer. Also rewrite when `test_series_prices.py` names a series without prices. Read the difference before you commit it.

For `step_one_weekly.sql`, pass the parameters `window_start`, `window_end` and `revision`, one revision per run, and compare the same approved requests on each. A missing release event is inconclusive. Check `missing_input_token_counts` and `uncounted_calls` before comparing token totals.
