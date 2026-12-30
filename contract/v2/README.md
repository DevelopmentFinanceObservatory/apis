# Preview contract and trial

[openapi.json](../openapi.json) is the v1 document. The app does not serve it. The
SDK's contract sync copies it.

[openapi.yaml](openapi.yaml) defines the preview routes, schemas and
limits. Run these commands from this directory after an edit.

```sh
python gen_identity_schemas.py
python strict.py
python policy.py
python ../../scripts/sync_v2_openapi.py
python test_trial_conformance.py
python replay_journeys.py
python validate_mock.py
```

`gen_identity_schemas.py` rewrites part of `openapi.yaml`, so it comes first. `strict.py` writes `openapi.strict.json`, the closed form the service's tests and the mock
validate against. `sync_v2_openapi.py` writes the packaged copy the service serves,
`src/dfo_apis/v2/openapi.json`. The first three commands accept `--check` to detect stale
generated files.

The service serves the packaged copy without the operations under `/internal/` and the schemas
only they use, so `GET /v2/openapi.json` lists public operations alone. `openapi.yaml`, the
packaged copy and the strict form keep those operations for tests and mocks, each with its
callers in `x-called-by`: the public repositories `website` and `ai`, `evaluation` for this
repository's answer evaluation, and `analytics jobs`.

`test_trial_conformance.py`, `replay_journeys.py` and `validate_mock.py` start local mocks. The journey replay checks the
quickstart and journeys (a) through (i), including refused requests.
The task replay follows scripted calls. It cannot score an agent's answer.

## Breaking changes

`contract/v2/check_breaking.sh <earlier openapi.yaml>` lists the changes that break a client of
the earlier document, by the rules in `.oasdiff.yaml` and `oasdiff-levels.txt`. It needs Docker.
The `v2-breaking-changes` workflow runs it on each pull request that changes this directory,
against the contract on `main`, or on the target branch while `main` has none. A breaking change
is a warning while the service's stability is `preview`.

## Blind naming trial

Start `python mock_server.py --port 8765 --capture-bodies`. Create a fresh
directory for each run, using an opaque label. For example, run

```sh
python make_run.py T12 a1 --output-dir /tmp/dfo-trial --steps-name analyze
python make_run.py T13 b1 --output-dir /tmp/dfo-trial --chart-name create_component
```

Compare `run_steps`, `analyze` and `derive` on T12 and T16. Compare `chart`
and `create_component` on T13. The switches only change the names in the
trial. The wrapper dispatches to the same handlers with the generated schemas.
Give each fresh agent the task's words and access only to `./dfo tools` and
`./dfo <tool> '<arguments>'` in its directory. Score the answer against
[tasks.md](tasks.md) and inspect the call log with `python score_run.py <world>`.
Use the full directory name printed by `make_run.py`, including its unique suffix, as the world.
Repeat void runs in new worlds. Report valid misses separately from contract
failures under the [owner’s trial decision](https://github.com/DevelopmentFinanceObservatory/apis/blob/1142325780beb1b8fd4892d2b06668c4a4a1c719/docs/design-review/07-migration.md#14-decisions-for-the-owner).
T12 starts with 44 providers. Its DAC edit
uses the provider list in T03 and the same points as the original T12 series.

## Design references

Section numbers in comments refer to the [contract design](https://github.com/DevelopmentFinanceObservatory/apis/blob/6eb790a431499ad90ce1093e3b84aeb150b373a1/docs/design-review/05-target-contract.md).
The [code register](https://github.com/DevelopmentFinanceObservatory/apis/blob/6f9e217299c9d69e009b317f5533014b36f2381a/docs/design-review/appendix-c-codes.md) records the original problem and warning codes.
The preview itself is defined in [openapi.yaml](openapi.yaml).
