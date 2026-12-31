# Composition (`dfo_apis`)

`dfo_apis` provides the root application factory and composition entrypoint for the service. It mounts the `/v2` routes and the Search, Datasets, Graph, and Presentation surfaces onto the shared `dfo_data_tools.platform` FastAPI application.

---

## Application factory

The service exposes a zero-argument FastAPI factory at `dfo_apis.app:create_v2_app`, which the container and `just dev` run:

```bash
uvicorn --factory dfo_apis.app:create_v2_app --host 0.0.0.0 --port 8083
```

`create_v2_app()` calls `create_app()`, which:
- Initialises shared platform middleware (proxy headers, trace ID generation and propagation via `x-dfo-trace-id`, and CORS origin handling).
- Manages the shared `SaturationTrackingExecutor` thread pool.
- Overrides OpenAPI generation to document RFC 9457 problem detail error envelopes (`application/problem+json`).
- Registers a merged `/codes/{code}` registry route across all mounted surface catalogues.
- Mounts active surfaces and `/v2` route groups based on runtime configuration.

The API app also serves `GET /internal/refresh`, which is absent from its OpenAPI document. Cloud Run gives an instance CPU only while a request is open, so a liveness probe calls the route on every instance, and a due graph release or origin catalogue swap runs while the probe's request is open (`dfo_apis.serving_refresh`). An instance's first call also stays open until the first builds of the skills index, the Graph schema, the UN terms and the variables table have ended, so they have CPU on an instance with no traffic. The route waits up to 50 seconds in all, so give the probe a 60-second timeout. It answers 200 after a failed or unfinished swap or build, and the instance keeps serving what it had. While the probe runs, ordinary requests start no rechecks. If its calls stop, requests start them again after three recheck intervals. The worker app does not serve the route: it swaps before it claims an operation or a v2 job.

The v2 contract, `contract/v2/openapi.yaml`, names the callers of each `/internal/` operation it lists in `x-called-by`. These internal routes are in no contract:

| Route | Called by |
| :--- | :--- |
| `GET /internal/components/sample` | analytics jobs |
| `POST /internal/components/delete-account`, `POST /internal/components/move-guest` | `website` |
| `POST /internal/accounts/key-usage`, `POST /internal/accounts/reset-key-usage` | `website` |
| `GET /internal/refresh` | the Cloud Run liveness probe |
| `GET /readyz` | the Cloud Run startup probe |
| `GET /readyz/v2/schema`, `GET /readyz/v2/un-terms`, `GET /readyz/v2/stated-scope` | the deploy's warm step (`.github/scripts/deploy_warm.sh`) |
| `POST /internal/datasets/operations/{operation_id}/run`, on the worker app | Cloud Tasks |

---

## Surface composition

Surfaces are managed through two functions in `dfo_apis.app`:

- `deployed_surfaces()`: Returns surfaces enabled for the current runtime environment. Search mounts unconditionally. Datasets, Graph, and Presentation mount when their respective configuration flags evaluate to `1` or `true`.
- `all_surfaces()`: Returns every supported surface regardless of runtime configuration. Platform conformance test suites use this function to verify contract compliance across all surfaces.

Gated surface packages are imported lazily inside activation branches. Importing `dfo_apis.app` runs without pulling in database drivers or downstream optional dependencies when those surfaces remain disabled.

---

## Mounted surfaces

A surface loads what the `/v2` routes read and serves no route. Its reserved prefix (`/api/search`, `/api/datasets`, `/api/graph`, or `/api/presentation`) answers `404`.

| Surface | Gate Variable | Dependencies and Prerequisites |
| :--- | :--- | :--- |
| **Search** | _Always active_ | Gemini API key (`GEMINI_API_KEY`), Data Commons graph client, SDMX client, `dfo_data_tools.materialise` pipeline |
| **Datasets** | `DFO_DATASETS_SURFACE` | PostgreSQL (`dataset_store`), `DATASET_STORE_RUNTIME_DB_USER`, GCS storage (`DATASETS_ARTIFACT_BUCKET_WORKING`, `DATASETS_ARTIFACT_BUCKET_PINNED`) |
| **Graph** | `DFO_GRAPH_SURFACE` | `resolvekit`, Data Commons Platform endpoint (`GRAPH_DCP_BASE_URL`) |
| **Presentation** | `DFO_PRESENTATION_SURFACE` | PostgreSQL (`presentation_store`, `dataset_store`), `PRESENTATION_STORE_RUNTIME_DB_USER`, `DATASET_STORE_RUNTIME_DB_USER`, catalogue release |

The `/v2` route groups mount by their own settings, listed in the [API reference](../../docs/reference.md#mount-settings).

---

## Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DFO_DATASETS_SURFACE` | `false` | Set to `1` or `true` to load the Datasets surface. |
| `DFO_GRAPH_SURFACE` | `false` | Set to `1` or `true` to load the Graph surface. |
| `DFO_PRESENTATION_SURFACE` | `false` | Set to `1` or `true` to load the Presentation surface. |
| `K_SERVICE` | Set by Cloud Run | Present on every Cloud Run service. Search then resolves one fixed question at startup, before the app serves, so the first visitor finds its tables in memory, and the API service does not start without `DATASETS_SERVICE_TOKEN_AUDIENCE` and an account in `DATASETS_PRINCIPAL_ACCOUNTS` with a grant other than `records`. Leave it unset elsewhere. |
| `DFO_CORS_ORIGINS` | `""` | Comma-separated list of allowed CORS origins. Dev leaves it empty, which disables CORS headers outside the public reads. Every `/v2` and `/v` `GET` allows any origin whatever it lists. See the `infra` repository's `infra/dfo-dev/apis/README.md` for dev deployment configuration. |
| `DFO_EXECUTOR_MAX_WORKERS` | `32` | Worker thread capacity for the platform-wide asynchronous thread executor
