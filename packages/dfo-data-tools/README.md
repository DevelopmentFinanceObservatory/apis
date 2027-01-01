# dfo-data-tools

The domain logic that the services and jobs of this repository share. HTTP routes and storage are in `src/`.

| Subpackage    | What it does                                                                                                               |
| ------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `platform`    | Problem documents, error codes, request deadlines, telemetry, caches, and the publication of artifacts                     |
| `datacommons` | Clients of the Data Commons mixer: `sdmx` for observations, `graph` for nodes                                              |
| `indexes`     | The in-memory indexes the services answer from, and the origin catalogue job ([runbook](../../deploy/origin-catalogue.md)) |
| `materialise` | Reads observations, chooses facets, converts units and builds frames, then reshapes and exports them                       |
| `description` | The words of a description, composed from the recorded facts                                                               |
| `assembler`   | Resolves a component's intent against a frame and draws its payload                                                        |
| `release`     | The graph release: its format, the jobs that build and verify it, and the service that serves it                           |

## Decisions

Reads from the graph:

- **Only a read of one node alone proves that it has nothing.** A batch read can drop an arc or a node depending on which others share it, so an empty answer from a batch is read again singly.
- **A 403 page from the UN front door is a refused request and no outage.** The graph client halves such a read and tries the parts.
- **A read shared by several requests runs detached from any one's deadline.** Each caller bounds only its wait, so one impatient caller cannot fail the others.
- **One request reads one graph release and one catalogue.** They are bound in context variables, which do not cross `ThreadPoolExecutor.submit`, so work given to a pool runs under a copied context.

Caches:

- **A cache of graph data keys on the graph's generation.** The generation is the serving revision of our mixer, and a new one clears every cache. When it cannot be read, requests are still served and entries live for a shorter time. A cache built without a `generation` provider behaves as if it were unknown. [docs/reference.md](../../docs/reference.md) lists the settings.
- **A cache keyed on a release's `content_key` must not contain manifest values outside the views**, such as the release id or the read time, because two releases can share the key.
- **Background work runs only while a request is open**, since Cloud Run gives an idle instance no CPU. Polling is therefore triggered by requests.

Datasets and facts:

- **Search and a build use one facet election (`rank_pool`)**, so an answer and a build of its definition under the same window read the same facet.
- **Search and a build walk a variable's members under the same limits** and digest the same family.
- **A row's provenance is its dataset's id from the read on.** The member that reported it is in `reporting_organisation`. Facts recorded for a member are read for a dataset only through `indexes/source_facts/member_folds.py`.
- **A figure is admitted for a variable and a provenance together**, since a source can be admitted while one of its series is excluded.
- **A composite provenance is never read as a dataset.** Every reader derives its component identities first.

Frames and output:

- **Frames keep the grammar's column names, and only the writer renames them**, so a change of layout moves no content version.
- **Two implementations sum rows, and they must agree** on outputs and refusals: `groupby_sum` and the fold over codes in `groupby_codes.py`. Raise `SUM_FOLD_VERSION` when the rules for refusing a sum change, because records of refused sums key on it.
- **Writing a component pins no frame**, and neither does drawing it on another one.

Contracts with other repositories:

- **Caller keys must match the website's.** `address_key`, `account_key` and `fold_address` in `platform/wire/caller.py` compute what the website computes, and the pattern of MCP client names there must match dfo-ai's `common.caller.MCP_CLIENT_NAME`.
- **The eval gate runs `release/jobs/rebuild.py` inside older checkouts.** It imports little and reads newer names with `getattr`.

Other:

- **Job output never has a row's values**, nor an id that opens a share, a component or a conversation. Jobs state errors only through `platform/telemetry/job_output.py`.
- **Compression and the unfinished-body guard have a fixed place among the middleware.** `BaseHTTPMiddleware` re-emits every response as a stream, so compression goes inside every such layer and the guard outside.

## Install

The package is a workspace member here. From another repository, install it from git with the extras you need, and pin every package of this repository to one commit ([contract README](../../contract/README.md#install)):

```bash
uv add "dfo-data-tools[sdmx,formats] @ git+https://github.com/DevelopmentFinanceObservatory/apis.git@<rev>#subdirectory=packages/dfo-data-tools"
```

| Extra           | Enables                                                                             |
| --------------- | ----------------------------------------------------------------------------------- |
| `sdmx`          | `datacommons`, `materialise` and `indexes.skills_index`                             |
| `formats`       | `materialise.output.formats`, which writes CSV, Excel, Parquet and canonical frames |
| `surface`       | `platform.web.app` and `platform.web.version`, the FastAPI parts                    |
| `generation`    | `platform.generation`                                                               |
| `resolve`       | `indexes.entity_resolution`                                                         |
| `coverage`      | `indexes.series_coverage`, `gs://` artifacts and the origin catalogue job           |
| `graph-release` | The jobs that build a graph release from Spanner                                    |

Without an extra, `assembler`, the rest of `platform` and the `code_index` and `statvar_members` indexes import.

Reading observations (`materialise.run.pipeline`) also needs a graph release bound to the call, which names the dataset of each provenance.
