# Maintainer notes

For the ONE Data maintainers of this repository. Contributors need only [CONTRIBUTING.md](../CONTRIBUTING.md), and [deploy/README.md](../deploy/README.md) covers deployment.

## Code layout

The repository is one Python service in one container image. `src/dfo_apis/` has the `/v2` routes, the surfaces behind them and `app.py`, which composes both ([README](../src/dfo_apis/README.md)). `src/search/` is the question engine and its evaluation. `contract/` has the API contract, schemas and vectors. `packages/` has the packages other repositories install, and `dfo-data-tools`, whose `platform` is the shared HTTP layer. The platform depends on no API, so any API can use it alone.

### Registering a new package

Add a package under `src/` to `module-name` in `[tool.uv.build-backend]` of the root `pyproject.toml`. Without that an import works in a source checkout and fails in the image. A package under `packages/` joins the workspace by its directory. Give it a `pyproject.toml`, and add it to the root's dependencies and `[tool.uv.sources]`. Then run `uv sync`.

### Adding a route

Put a route in `src/dfo_apis/v2/`, in one of the groups `mount.py` composes, and in `contract/v2/openapi.yaml`. [contract/v2/README.md](../contract/v2/README.md) has the commands that render the contract's other files and the copy the service serves.

### Adding a surface

Add it to `_GATED_SURFACES` in `src/dfo_apis/app.py` with the setting that turns it on. Its `prefix` must be under `/api/`. Put only the surface's codes in `Surface.codes`, since a view that includes the platform's codes makes `create_app` raise `CodeCollision`. Where the code needs the full registry, build a separate view with `merge_catalogues`.

### Changing what the clients read

`packages/client-contract/src/dfo_client_contract/` is the only copy of what the DFO clients read beside the API: the next step for each refusal code, the client codes, the file formats and the client rules. Edit it there and run `just contract-test`. The clients read the wire format from `contract/v2/openapi.strict.json`.

## Local checks

`just` lists the recipes, and `just check` runs what CI runs. Some behave in ways the list does not say:

- `just test` runs only the tests that your Python changes reach. It runs everything after a change to any other file, and leaves out the contract checks (`just contract-test`).
- `just smoke` installs the commit at HEAD, so uncommitted changes are not tested.

### Invariant grids

Two test modules check the invariants of an answer on every cell of a grid of factors. CI runs a sample of the cells, and `.github/workflows/full-grids.yml` runs all of them each night and opens the issue "Nightly full grids: failing".

Invariant I9 compares each answer's requests with a recorded bound. A pull request that changes an answer on purpose fails it with `has no door to be held to`, and records the bound again:

```bash
uv run python -m tests.apis.search.support._answer_invariants_record measure <file>.jsonl
uv run python -m tests.apis.search.support._answer_invariants_record write --branch <file>.jsonl --grow "<the answer that changed>"
```

### Reading the dev graph locally

`just dev`, `just sdmx-live` and the scripts read the dev Data Commons service, which needs a Google ID token. User credentials cannot mint one, so sign in as a service account:

```bash
gcloud auth application-default login --impersonate-service-account=<service account>
```

You need `roles/iam.serviceAccountTokenCreator` on the account, and the account needs `roles/run.invoker` on the service.

`just sdmx-live` also needs `SEARCH_GRAPH_TOKEN`. An empty result means the service has an empty graph. An `SdmxUnexpectedResponseShapeError` means that the token is missing or wrong.

### First-party calls to a local app

A caller proves itself to a local app as to a deployed one, with a Google ID token in `x-dfo-service-token`. Name an audience and an account you may impersonate in `.env`, then start `just dev`:

```bash
DATASETS_SERVICE_TOKEN_AUDIENCE=http://localhost:8083
DATASETS_PRINCIPAL_ACCOUNTS={"publish": ["<service account>"], "refresh": ["<service account>"]}
```

Mint the token, which lasts an hour:

```bash
gcloud auth print-identity-token --impersonate-service-account=<service account> \
  --audiences=http://localhost:8083 --include-email
```

Without an account to impersonate, start `just dev-test-accounts` instead. It accepts the unsigned tokens of one test account per grant:

```bash
uv run python -c 'from tests.service_accounts import service_headers; print(service_headers("refresh"))'
```

## Evaluation

The evaluation asks a running app the questions in `corpus/` and checks each answer. [corpus/README.md](../corpus/README.md) describes a case, and the docstring of `scripts/eval_paired.py` explains the verdicts. To score a local build:

```bash
just corpus-check                                  # validate the cases
just eval-app 8100                                 # serve an app without response cache or model memo
just eval-run http://127.0.0.1:8100 --test-accounts --file crs     # or --case <id>, repeatable
just eval-paired http://127.0.0.1:8100 http://127.0.0.1:8101 <base-sha> --test-accounts
```

To score a deployed service, run it behind `gcloud run services proxy` and set `DFO_APIS_AUDIENCE` to its URL.

### The gate on a pull request

`.github/workflows/eval-gate.yml` compares the pull request's build with its base. It runs by itself on a pull request into `main` that is out of draft. On any other, add a label:

- `run-eval` runs the `core` cases and every case the pull request adds or changes.
- `run-eval-full` runs every eligible case.

The label is removed when the run starts, so add it again for another run. Pull requests from forks get none, since the run needs secrets.

The gate is advisory. It posts one comment with the findings, and the reviewer decides whether a regression is acceptable. The `Eval gate` check fails only when the run could not judge the pull request, and no label overrides it. A later run for the same head and base reuses the result for 30 days. To run it anyway:

```bash
gh workflow run eval-gate.yml --ref <head branch> -f pr=<number> -f force=true   # add -f scope=full for every case
```

When a case exposes a fault of the engine, leave its correct expectation in place and give it a `known_failure` with the issue that tracks the fault.

### The nightly

`.github/workflows/eval-nightly.yml` scores the deployed dev service at 04:17 UTC. On Sunday it runs every eligible case. On the other days it runs the core cases, and only when dev serves a new graph release or origin catalogue. A core day takes the full run when no full run has judged for seven days. A change of code, model or threshold alone waits for Sunday. Dispatch the workflow to run a tier at once, since a dispatched run never skips.

Results go to Langfuse and to the eval runs bucket, where [dfo-evals](https://github.com/DevelopmentFinanceObservatory/evals) reads them. If the upload fails, dispatch the nightly again from `dev`. A failure opens an issue only while the repository variable `EVAL_NIGHTLY_ALERT` is `true`.

## CI

Each workflow's header comment says what it does and why. Three things are easy to miss:

- `ci` is the one check to require in branch rules. It passes when every other job passed, or was skipped because the same tree passed in the last seven days.
- A push to `main` runs no tests, since `main` takes only commits that were tested.
- A draft pull request runs the prose check alone.

Dependabot updates the actions, the lock file and the base images. Update these by hand:

- The PostgreSQL service images, from `docker buildx imagetools inspect postgres:18`.
- The actionlint image and zizmor release, in both `ci.yml` and the `justfile`, and the actionlint release in `.pre-commit-config.yaml`.

uv ignores releases younger than seven days, so a Dependabot security update to one fails to lock. The comment beside `exclude-newer` in `pyproject.toml` says how to let one package through. Each package under `packages/` and each script under `contract/tools/` has the same setting in its metadata.

## Releases

`dev` is the default branch and deploys to `dfo-dev` after each green CI run. `main` is production, and only a pull request from `dev` moves it. `v2` deploys to the v2 environment.

To release to production:

1. Check the commit on `dfo-dev` against the live graph.
1. Open a pull request from `dev` into `main`. It needs CI and one approval.
1. Merge it. `.github/workflows/deploy-prod.yml` then waits for a member of the `release` team to approve the `production` environment.

Publishing a GitHub release also copies the contract and its packages to the `spec-kit` repository, once that is switched on ([contract/tools/README.md](../contract/tools/README.md)). `contract/SOURCE` names the spec-kit commit the contract came from. Merge commits imported from spec-kit without squashing, since CI checks that they are in this repository's history.

`just build` and `just run` build and run the image locally, and `just deploy` tags it. None of them pushes an image, since only the workflows deploy.
