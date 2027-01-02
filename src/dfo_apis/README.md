# Composition (`dfo_apis`)

`dfo_apis` composes the service: it mounts the `/v2` routes, and the Search, Datasets, Graph and Presentation surfaces behind them, on the shared HTTP platform in `dfo_data_tools.platform`. The container and `just dev` run the factory `dfo_apis.app:create_v2_app`.

A surface loads the stores, clients and caches that the `/v2` routes read, and serves no route. Its prefix, such as `/api/datasets`, stays reserved and answers `404`. [docs/reference.md](../../docs/reference.md) has the settings that mount the surfaces and the route groups.

## Decisions

### The app

- **Packages of a surface are imported only when it is on.** An installation of the search engine alone then does not need a database driver.
- **Swaps of published data run inside a request.** Cloud Run gives an instance CPU only while a request is open, so a background swap would starve on a quiet instance. A liveness probe calls `GET /internal/refresh`, which stays open for up to 50 seconds while a newer graph release or origin catalogue loads, or while the first builds after startup finish. Give the probe a 60-second timeout. The route always answers 200, since a failed liveness check would restart an instance that still serves its old data. If the probe stops, ordinary requests start the checks again.
- **A misspelt `DFO_PUBLIC_EDGE` stops the service.** Any other unknown mount flag counts as off, but reading this one as off would leave a public service unchecked.
- **On Cloud Run the service needs a first-party caller.** It refuses to start without `DATASETS_SERVICE_TOKEN_AUDIENCE` and an account with a grant other than `records`, because it would refuse the website.

### Answers and definitions

- **An id is stored before it is named.** An answer writes the definition of every dataset id in an event before the event leaves, so no client gets an id that the service does not know.
- **Every edit offered can be stored.** Search answers and the options route check an edit by the same rules as `POST /v2/datasets` before they offer it.
- **A stored id is permanent.** All checks that the definition alone decides run before it is stored. Posting a definition back with the bytes already stored is accepted without reading a taxonomy or the graph, so that later changes to those leave it restorable. The inputs of a calculation are still checked.
- **Cited addresses keep answering.** An old dataset id with an entry in the id map answers `308`, and a version is found by its row, whatever became of its dataset id.
- **Withdrawn figures are removed after every cache.** A takedown then takes effect without waiting for a cached answer to expire.
- **Logs have no query text.** They have a keyed digest of the question at most, so no log line can show what someone asked. Keep this in any new line.

### Limits and builds

- **A refusal for lack of room costs nothing.** An answer is screened, then takes its place in the instance, and only then spends the caller's limits.
- **Model spend is reserved before the call.** The most a call can cost is reserved in one statement, so concurrent requests cannot pass the ceiling. When the outcome of a call is unknown, the larger charge stands. No reservation is released twice.
- **Only the request that starts a build pays for it.** Every limit and takedown check comes before a request joins a job, and a stored version or a joined job uses no build allowance.
- **An inline build runs only while its request is open**, for the same reason as the swaps. When the wait ends, the worker takes the job.

## Routes outside the contract

`contract/v2/openapi.yaml` names the callers of the `/internal/` operations it lists in `x-called-by`, and their grant in `x-caller`. These routes are in no contract:

| Route | Called by |
| :--- | :--- |
| `GET /internal/components/sample` | Analytics jobs, with the `verify` grant |
| `POST /internal/components/delete-account`, `POST /internal/components/move-guest` | The website, with `component_accounts` |
| `POST /internal/accounts/key-usage`, `POST /internal/accounts/reset-key-usage` | The website, with `component_accounts` |
| `GET /codes/{code}` | Anyone, for the definition of a code. With `DFO_PUBLIC_EDGE` on, service accounts alone |
| `GET /internal/refresh` | The Cloud Run liveness probe |
| `GET /readyz`, while `DFO_WARM_BEFORE_READY` is on | The Cloud Run startup probe |
| `GET /readyz/v2/schema`, `GET /readyz/v2/un-terms`, `GET /readyz/v2/stated-scope` | The deploy's warm step (`.github/scripts/deploy_warm.sh`) |
| `POST /internal/datasets/operations/{operation_id}/run`, on the worker app | Cloud Tasks |
