# Graph surface

The Graph surface answers `/v2/graph` and `/internal/graph`. It reads Data Commons Platform (DCP) directly and has no database. The [Graph README](../src/dfo_apis/graph/README.md) describes the package and warm startup, and `src/dfo_apis/graph/config.py` has every setting with its default.

## Turn it on

Set `DFO_GRAPH_SURFACE` to `1` or `true`. The service then fails to start, whatever else it serves, unless it has all of these:

- `GRAPH_DCP_BASE_URL`, the DCP API root. The surface reads the nodes and the SDMX availability under it.
- An [origin catalogue](origin-catalogue.md) that loads, at `ORIGIN_CATALOGUE_URI`.
- A [graph release](graph-release.md) that opens, at `GRAPH_RELEASE_URI`.

Leave the surface off in an environment that lacks one.

`GRAPH_DCP_TOKEN` is optional. DCP's firewall challenges requests from datacentre addresses, such as CI runners, and lets through a request with this token in `x-graph-token`. Search and Datasets send the same secret, as `SEARCH_GRAPH_TOKEN` and `DATASETS_GRAPH_TOKEN`. Give the three surfaces the same graph root too, since they then share one cache of facet profiles.

## Settings with a trade-off

- `GRAPH_NODE_POOL_SIZE` is the number of graph reads that run at once. A read beyond it is refused with a retryable 503. A read that has timed out keeps its place until the graph answers, so a slow graph fills the pool.
- `GRAPH_SCHEMA_CHECK_TIMEOUT_SECONDS` must be no larger than `GRAPH_RESOLVE_TIMEOUT_SECONDS`. Two checks run at once in a process, apart from that pool. One check can send several hundred requests to the graph when the graph refuses batches.
- `GRAPH_RESOLVE_TIMEOUT_SECONDS` (30) is the deadline of a name lookup, and `GRAPH_NODE_TIMEOUT_SECONDS` (10) of a node, listing or members request and of a wait for a schema build. A request past its deadline answers 504, and a wait for a schema build a retryable 503. `GRAPH_SDMX_TIMEOUT_SECONDS` (30) is the HTTP timeout of a read from the UN deployment.

## Requests answer 503

Look for `thread pool graph-dcp saturated` in the log. It means every place in the pool is taken. Check whether the graph is slow: an upstream response over 2 seconds logs a warning too. If the graph is healthy and the load is real, raise `GRAPH_NODE_POOL_SIZE`, which infra sets in `infra/stacks/apis/main.tf`.

## The service crash-loops on the resolver cache

The sign is a `sqlite3.OperationalError` at an `ATTACH DATABASE` during startup, such as `attempt to write a readonly database` or `unable to open database file`. Neither message names the cause, which is that the process did not find the cache built into the image.

The resolver, `resolvekit`, combines its country and region packs into one SQLite file. Opening the packs writes files beside them, and the running service cannot write to the image. So the image build runs `scripts/warm_resolvekit_cache.py`, which builds the file once at `/app/resolvekit-cache` and makes it safe to open read-only. A process that misses this cache tries to build it again, and fails.

1. Check that `RESOLVEKIT_CACHE_DIR` is `/app/resolvekit-cache`. The Dockerfile sets it, so a deployment should not.
2. Check what changed in the image. The cache's key covers each pack's identity, size and modification time, and `resolvekit`'s cache format. An upgrade of `resolvekit` changes the key, and so does anything that alters the packs after the cache is built.
3. Roll back to the previous image while you fix the build.

CI catches this in the step "Run the image read-only and confirm the Graph surface starts". Keep it green when you upgrade `resolvekit`.

The pack of the graph release's organisations is separate. Each process builds it in its temporary directory at startup and for each new release, so that directory must be writable.
