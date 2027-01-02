# Settings reference

The API's routes, limits and errors are in [`contract/v2/openapi.yaml`](../contract/v2/openapi.yaml), and the [API guide](guide/quickstart.md) explains how to use them. This page has what the contract does not state: which settings mount the routes, the headers the platform adds, and the settings that `.env.example` leaves out.

Settings come from the environment, or from `.env` at the repository root.

## Mount settings

Each setting is on when it is `1` or `true`. Search always loads.

| Variable                   | Loads                                                | `/v2` routes it mounts                            |
| :------------------------- | :--------------------------------------------------- | :------------------------------------------------ |
| `DFO_DATASETS_SURFACE`     | The dataset and file stores and the build pipeline   | Datasets, jobs and search                         |
| `DFO_GRAPH_SURFACE`        | The graph release, node readers and origin catalogue | Graph                                             |
| `DFO_PRESENTATION_SURFACE` | The component and share store                        | Components, when `DFO_DATASETS_SURFACE` is on too |
| `DFO_WORKER_SURFACE`       | The app that runs queued builds, in place of the API | None                                              |

Every deployment serves `GET /v2` and `GET /v2/openapi.json`, which lists only the routes that are mounted.

## Platform headers

| Header                      | Present on                                                                                                                                                                                                                    |
| :-------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `x-dfo-commit`              | Every response: the commit the image was built from.                                                                                                                                                                          |
| `Strict-Transport-Security` | Every response.                                                                                                                                                                                                               |
| `x-dfo-trace-id`            | Every response except one marked `Cache-Control: public`. A problem body has the same id in `trace_id`.                                                                                                                       |
| `Server-Timing`             | Every `/v2` and `/v` response and the `/internal` ones of the contract, with `app`, the time to the start of the response, and the phases the request recorded. Other responses have `total`, except public ones and streams. |
| `X-Robots-Tag`              | Every response, as `noindex`, while `DFO_PUBLIC_EDGE` is on.                                                                                                                                                                  |

## Settings

`.env.example` explains the settings of model keys and spend per caller, the stores, first-party accounts, the public edge, visitor tokens and API keys. The [Datasets](../src/dfo_apis/datasets/README.md#configuration) and [Graph](../src/dfo_apis/graph/README.md) READMEs have the rest of theirs.

| Variable                                         | Default                 | Purpose                                                                                                                                                                                |
| :----------------------------------------------- | :---------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SEARCH_BINDER`                                  | `jev`                   | The model that binds each part of a question: `jev`, `gemini` or `shadow`. Dev and production run `jev`.                                                                               |
| `TYPESAFE_API_KEY`                               | None                    | The key for Jev. The app refuses to start without it, unless `SEARCH_BINDER` is `gemini`.                                                                                              |
| `SEARCH_GRAPH_TOKEN`                             | None                    | The `x-graph-token` value that the graph's firewall admits.                                                                                                                            |
| `SEARCH_REQUEST_TIMEOUT_S`                       | `45`                    | Deadline of a search request, in seconds.                                                                                                                                              |
| `DFO_SPEND_CEILING_USD`                          | `10`                    | The most `/v2` spends on models in a UTC day. [deploy/README.md](../deploy/README.md#model-spend) says how callers share it.                                                           |
| `DFO_GRAPH_GENERATION_SERVICE`                   | None                    | The Data Commons service whose serving revision tells the caches that the graph changed, as `projects/<p>/locations/<r>/services/<s>`. Unset, graph caches use their shorter lifetime. |
| `DFO_GRAPH_GENERATION`                           | None                    | A fixed value in its place, for a local graph that is no Cloud Run service.                                                                                                            |
| `DFO_GRAPH_GENERATION_FOLLOWS_RELEASE`           | `false`                 | Takes the revision from the bound graph release instead. Caches then clear when a new release serves, and no cache read calls the Cloud Run Admin API.                                 |
| `GRAPH_CACHE_MAX_AGE_SECONDS`                    | `86400`                 | Lifetime of a cached graph read. At most a day, the time the UN's servers cache their data.                                                                                            |
| `GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS` | `3600`                  | The same while the graph's revision is unknown. At most the value above.                                                                                                               |
| `DFO_CORS_ORIGINS`                               | None                    | Origins, separated by commas, that browsers may call from. A `GET` under `/v2` or `/v` answers any origin.                                                                             |
| `DFO_EXECUTOR_MAX_WORKERS`                       | `32`                    | Threads of the shared executor.                                                                                                                                                        |
| `PORT`                                           | `8080` in the container | The port the container listens on. `just PORT=9000 dev` sets the local one, 8083 by default.                                                                                           |
| `DFO_BUILD_COMMIT`                               | `unknown`               | The commit in `x-dfo-commit`. The image build sets it.                                                                                                                                 |
| `K_SERVICE`                                      | Set by Cloud Run        | Makes the service ask one fixed question at startup, so the first visitor finds its tables in memory, and require a first-party caller. Leave it unset elsewhere.                      |
