The Graph API surface reads Data Commons Platform (DCP) graphs and the tables DFO maintains alongside them. It resolves free text to graph references, describes any node the graph has under one envelope per kind, lists what belongs to a node (codes, datasets, variables, facets, group and region members), assembles a per-source documentation document rolled up from a Dataset's Provenance children, and serves the deployment's schema with a check for candidate `StatVar` definitions.

The surface mounts at `/api/graph` and operates as an independent composition root within `dfo-apis`.

## Warm startup

All settings default to off. `DFO_STARTUP_TIMINGS=true` logs
`apis_surface_started` with the surface name and elapsed milliseconds for
each lifespan entry. `DFO_WARM_BEFORE_READY=true` adds the internal
`GET /readyz` probe. It answers 200 only while the whole API lifespan is
active. Search builds the resolver on a thread and waits for the first
skills index. Graph loads its schema, validation lookup, usage documents,
UN terms, and variables before serving and before release or catalogue swaps.

1. Bootstrap the graph release and origin catalogue with both pointers present.
   Apply the planner grants with publishing off before enabling the checks.
   Deploy the new API image and both scheduled jobs with warm startup off.
   Match the API's mixer URL and UN settings in both jobs. Set
   `graph_publish_documents` in Terraform to supply `DFO_PUBLISH_DOCUMENTS=true`,
   the two bucket roots, and job permissions. The existing job commands load
   the installed application hooks, including on deploy retries. Wait for
   release, scheduled catalogue and candidate executions started under the
   old configuration to finish. Execute `python -m dfo_data_tools.release.jobs.verify`
   on the release job with publishing enabled to check the reader versions
   against Terraform before preparing the pair. Both producers and the
   catalogue candidate also check the pins before building.
2. Run `python -m dfo_apis.graph.release_documents --current` with the
   release job's environment to prepare the existing pair. Subsequent
   catalogue publications stage immutable uploads and build the bundle
   before taking the release lease. Under the lease, the job rechecks the
   release and mixer, writes the bundle and checks lease ownership before
   committing the catalogue pointer. Both producers write a compressed file
   under `GRAPH_RELEASE_URI/graph-documents-v1/` and then publish its key
   in `refs/{release_id}/{build_id}/{variant}.json` under that directory.
   The variant is `un` or `base`. Only then can the input pointer advance.
   These files need separate retention while the corresponding releases can
   still serve. During a UN outage the catalogue publisher can leave the
   UN terms cache empty. The terms endpoint retries on demand. The release
   publisher retains its dependency backoff.
3. Measure startup first using `DFO_STARTUP_TIMINGS`. Include container
   provisioning and the time until `/readyz` responds on a staged revision.
   Check the slowest starts against the 240-second probe budget before
   routing traffic. Follow the zero-traffic rehearsal and cleanup in
   `infra/dfo-dev/apis/README.md`. Surface timings alone omit provisioning.

   Terraform sets `DFO_WARM_COLD_FALLBACK=true`. The service still needs
   valid configuration and the core release and catalogue. A failed
   skills warmup leaves the background retry running. Graph gives the
   Admin poll ten seconds to confirm the mixer and limits the entire
   optional Graph startup wait to 45 seconds. Skills can also wait up to
   45 seconds. Both waits end by 180 seconds from service composition. A changed
   or unknown revision, invalid bundle or failed read logs a warning and
   leaves the service to build its caches cold. A cache failure during
   a swap also allows cold reads. The probe can succeed while schema
   requests return `schema_building` 503s. Inspect the warnings before
   accepting a rehearsal.

   The bundle identifies the source registry packaged in the publisher
   image. An absent or different digest forces a cold rebuild of source
   filters. Backfilling the same immutable pair cannot replace that bundle.
   Publish the new catalogue with the matching registry before rehearsing.

   A release swap refreshes the catalogue and mixer, downloads the bundle
   and decodes the variables table before draining Datasets requests.
   The guarded phase builds the release views and validates the staged
   data against them. A concurrent catalogue change can delay the release
   until the next recheck. Check peak memory and latency during swaps.

   Each schema and usage cache entry includes the bound catalogue build in
   its key. A catalogue swap preserves the prepared entries. A mixer
   revision change clears them.
4. Before pinning an older release, verify it has a document for the current
   catalogue or disable warm startup first. To back out, restore the previous probe and revision, then disable
   `graph_publish_documents` on both jobs. The published files leave release ids intact.

## Architecture

```
 POST /resolve        GET /node/{dcid}      GET /node/{dcid}/members     GET /documentation/{dcid}
                      POST /nodes           GET /roots                   GET /sources
                      GET /variables  GET /variables/table
                      GET /schema  GET /schema/terms  GET /schema/usage  POST /schema/check
                      GET /schema/terms/un_system
                      GET /schema/usage/base  GET /schema/usage/un_system
                      GET /schema/node/{dcid}
      |                    |                        |                            |
      v                    v                        v                            |
+------------------+  +------------------------------------------+               |
| EntityResolver   |  | In-process tables: code index, origin    |               |
| (resolvekit      |  | catalogue, membership policy, coverage   |               |
| match, gate,     |  | index. The node card also reads a facet  |               |
| confirmation)    |  | profile and the SDMX availability.       |               |
+------------------+  +------------------------------------------+               |
      |                    |                        |                            |
      v                    v                        v                            v
+---------------------------------------------------------------------------------------+
|          GraphNodeReader (DCP) behind DcpReadExecutor: one admitted read per worker   |
+---------------------------------------------------------------------------------------+
```

### Components

- **Entity resolution (`dfo_data_tools.indexes.entity_resolution`)**: Free-text resolution and graph confirmation both run inside the shared `dfo_data_tools.indexes.entity_resolution.resolver.EntityResolver` component (`packages/dfo-data-tools/src/dfo_data_tools/indexes/entity_resolution`), acquired once per process (`dfo_data_tools.indexes.entity_resolution.shared.acquire_shared()`) and shared with Search when both are mounted in the same deployment. It resolves over `resolvekit`'s four bundled country-level geo modules plus `dfo_graph`, a custom pack of the served graph release's entity records (`dfo_data_tools.indexes.entity_resolution.shared.MODULE_IDS`). The geo modules are composed into the image at build time (`scripts/warm_resolvekit_cache.py`); the `dfo_graph` pack is built at startup from the release and for each new release before it is served (`dfo_data_tools.indexes.entity_resolution.shared.follow_swaps`), and a request resolves with the pack of the release bound to it. The SQLite engine under `resolvekit` is thread-affine, so all matching queries run on the component's single-worker thread. Graph confirmation runs on this surface's DCP-read executor. The resolve door maps the component's result onto the wire and takes a group's or region's count, link and inline members from the membership policy, with no graph containment read.
- **Membership policy (`dfo_data_tools.indexes.entity_resolution.pack.membership.MembershipPolicy`)**: The lifespan publishes the shared resolver's policy as `NODE_MEMBERSHIP_SLOT`. The resolve, node and members doors classify and list groups and regions from it. It contains 48 groups, taken from resolvekit's curated membership (13 of them date their rows, so they accept `as_of`), and 29 regions, whose members are the UN M49 lists `data/place_members.json` declares (undated); resolvekit names the regions and their members. `data/membership_policy.json` declares which region projections those lists have only in part. Search and Datasets read `Membership.places` for a set asked for by name: its countries, other states and territories, so that its sum equals the total its source publishes. The routes here list one projection at a time. A group takes its resolvekit id as its dcid. `entity_resolution/data/group_ids.json` replaces the ids of the groups whose membership has its graph node: the G7 (`groups/G7`) is `GroupOfSeven`, and the OECD (`groups/OECD`) is `undata-geo/G00406000`. It also maps seven DAC regions to the region whose countries they list ("Africa (DAC)" to `africa`, "Caribbean (DAC)" to `Caribbean`, and Central America, Melanesia, Micronesia, Polynesia and Southern Africa); the policy keeps only the region under that id and refuses to build when the two member lists differ (`build_policy`). Resolvekit's other 46 groups keep their ids.
- **Kinds (`dfo_apis.graph.wire.kinds`)**: One list of 16 kinds serves resolve and the node route. `classify` gives a node its kind by a fixed order: membership policy groups, then `typeOf`, then the code index, then membership policy regions, units, aggregates and the resolver's place and organisation types.
- **DCP read executor (`DcpReadExecutor`)**: Graph confirmation reads, the node, members and documentation doors' reads and the variable card's name and currency reads all run on one bounded thread pool (`GRAPH_NODE_POOL_SIZE`). The executor admits one read per worker. A read that arrives while every worker is busy is refused at once as `503 service_unavailable`, which is retryable. A running read keeps its worker until it returns, after its request has timed out. The executor logs one WARNING when its workers fill (`thread pool graph-dcp saturated`) and an INFO line when they drain. Each read logs how long it waited between submission and a worker starting it (`DCP read <function> waited <n> ms for a worker`), and each upstream response logs its method, path, status and milliseconds to headers (`graph POST /core/api/v2/node answered 200 in <n> ms`), one line per attempt. Both lines are DEBUG, on the `graph_api` and `dfo_data_tools.datacommons.graph` loggers. A wait over 1 s (`dfo_apis.graph.config.DCP_QUEUE_WAIT_WARN_SECONDS`) or a response over 2 s (`dfo_data_tools.datacommons.graph.transport.SLOW_RESPONSE_SECONDS`) logs at WARNING instead, with the threshold, so it shows under the default log configuration. Facet-profile reads run outside this admission, on the process's shared facet profile cache (`dfo_data_tools.materialise.facets.shared_profiles`), which Search and Datasets share when mounted beside it and naming the same roots.
- **Contract schema and refusal typing**: Responses conform to fixed Pydantic models, served as JSON Schema at `GET /api/graph/json-schema`. Error envelopes use RFC 9457 problem details.
- **Source documentation reader (`dfo_data_tools.materialise.reads.provenance_doc`)**: `GET /api/graph/documentation/{dcid}` submits one whole `read_provenance_doc` call to the DCP-read executor, since its five reads each depend on the last. It keeps each document in a single-flight cache keyed by the dcid, the request's origin catalogue build and the graph generation, caching up to `GRAPH_PROVENANCE_DOC_CACHE_SIZE` documents. Concurrent requests for one source share one read, a repeat request within a generation and build reads nothing, and a read that fails or that the executor refuses is not kept. Currencies and granularity stay out of the cached document and come from the coverage index on each response. It also fills `scope_and_units.years_covered`, rolled up from the same batched read. `scope_and_units.countries` has no graph answer at all. See the endpoint's section below.

---

## Endpoints

Every response, success or refusal, includes `x-dfo-trace-id`, `x-dfo-commit`, and a `Server-Timing: total` header. Graph success bodies have no body-level trace id. The header is the channel.

Reads that depend only on loaded tables or contain permanent gaps answer `Cache-Control: public, max-age=300` with a strong `ETag` and honour `If-None-Match` with `304`. A body with a gap that comes from a failed read or an unloaded index answers `no-store` with no `ETag`, so a shared cache has no transient fault (`dfo_data_tools.platform.web.static_response.gapped_public_json`). `POST` routes have no cache headers.

### `POST /api/graph/resolve`

Resolves a batch of 1 to 25 free-text strings to references the graph has. A result identifies one entity (`resolved`), the candidates the text names (`ambiguous`), nothing (`not_found`), or an entity the graph does not have (`not_held`). Countries, continents, UN subregions, continental unions, organisations, DAC aggregates, places below a country, membership groups (for example G7, G20, DAC, the EU, OECD) and, on request, codes are in scope; `geo.region` (loose undata-geo groupings such as WHO member-state lists) is excluded. A `resolved` or `ambiguous` outcome names entities that the input text itself names, by a listed name, alias, or code, or, in the fallback ladder below, by a spelling that folds to a listed name. A spelling-corrected match, for example "Lagos" resolving to Laos, comes back as `not_found` instead, with the corrected name as the first near match.

A text that resolves to nothing on the first pass gets one retry, with a leading "the" stripped (case-insensitive, only when followed by whitespace) and any trailing run of `.`, `,`, `;`, `:`, `!`, or `?` characters stripped. The retry's result replaces the miss only when it produces a survivor. "the EU" resolves to the European Union this way, and "Kenya." resolves to `country/KEN`. A name that includes the article, such as "the Gambia", resolves on the first pass and is untouched by the retry.

A text that still resolves to nothing, and opens with words that ask for each member of a set ("all", "every", "each", "any") or with a number, is read without them where the rest is a wording that reads as a set's members. "Every country in Africa" and "each of the 54 countries in Africa" resolve as "countries in Africa" does. A number has to be the set's member count, so "10 countries in Africa" stays `not_found`, and so does a narrower set ("every landlocked country in Africa").

A text with no listed-name survivor takes the description-arc fallback ladder, which tries Country, Continent, UNGeoRegion, then unrestricted description arcs. Each rung admits the nodes that list the text, compared after normalisation, as a `name` or `alternateName`. When none does, it admits the nodes whose `name` or `alternateName` matches after folding dashes, whitespace, soft hyphens, and apostrophes. An exact listing on any rung settles the text, so a listing on a later rung beats a folded match on an earlier one. A text that no rung lists exactly takes its earliest folded match. So "Taita-Taveta County" finds the node named "Taita–Taveta County". For a folded match `matched.text` is still the input as written. A dash at either end of the text stays as written.

#### Request constraints

- `texts`: array of 1 to 25 strings. Each is stripped of surrounding whitespace and must then be 1 to 200 characters.
- `kinds`: the kinds a candidate may have, one or more of `country`, `continent`, `subregion`, `continental_union`, `place_other`, `aggregate`, `organisation`, `group`, `code` and `other` (`resolve_kinds` on `GET /api/graph/capabilities`). Omitted, it admits the first eight, so a request without `kinds` equals one naming them. A candidate of another kind is removed. A text left with none answers with the other graph nodes of a requested kind that share its name, and returns `not_found` with the removed candidates as `near_matches` when there are none.
- `code_system`: the graph id of one code system (`CRSPurposeCodeEnum`) that narrows the `code` kind. Naming it without `code` in `kinds` is refused `400 request_invalid` at `/code_system`.
- `expand`: `["members"]` puts a group's or region's members inline in place of the link. At most 256 members are inline. The default is `[]`.
- Extra fields are forbidden (`extra="forbid"`).

#### Result grammar

All outcomes return HTTP 200 with one result per input text, index-aligned with `texts`. Every result has the same fields, and a field the status does not use is `null`.

| Status      | Condition                                                                                | Fields set                                                                                                           |
| :---------- | :--------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------- |
| `resolved`  | One entity the input text itself names.                                                  | `entity`, `matched`, `reading`, `near_matches`; for a group or a region also `projection`, `member_count`, `members` |
| `ambiguous` | Two or more entities the input text itself names, in the resolver's order.               | `candidates`, and `near_matches` when `kinds` removed the first match                                                |
| `not_found` | No candidate of the requested kinds survived. A spelling-corrected match lands here too. | `near_matches`                                                                                                       |
| `not_held`  | The resolver named a real entity, but this deployment's graph has no node for it.      | `entity`, with `kind` `null`                                                                                         |

Each `entity`, `candidates` entry and `near_matches` entry is `{ref, label, kind}`. `ref` is the graph dcid and `kind` is one of the 16 kinds on `GET /api/graph/capabilities`. `matched` is `{text, as}`: the listed text the input matched, and whether it is the entity's `name`, an `alias`, or a `code`. `reading` is `members` when the text names a group's members ("EU countries") and `entity` otherwise.

A group or a region resolves like any entity. A group phrase resolves only as a whole: through a name the group lists, a row of `entity_resolution/data/query_aliases.json`, or a wording generated from one of the group's names (`entity_resolution/group_wordings.py`: "G7 countries", "members of the G7", "countries in the European Union"). A group's generated wordings share one reading, whichever of its names they use: the members when the group's curated `query_aliases.json` rows ("<name> countries", "<name> members", "<name> member states") all read members ("EU countries", "European Union countries" and "countries in the European Union" read as the EU's members, and "G20 economies" and "Group of Twenty countries" as the G20's), and the group itself when they all read the group or none exists ("G7 countries"). A group whose curated rows disagree reads as itself. A phrase that adds a qualifier to a group name, such as "developing countries (DAC)" or "G7 countries (excluding Canada)", resolves to nothing. A group resolves to `kind` `group` whether or not the graph has a node for it, so "G7" resolves to `GroupOfSeven` with no graph read. A region is a `continent` or a `subregion` that the membership policy has, and a region the policy does not have has `null` for `projection`, `member_count` and `members`. For both, the entity's `label` is the membership authority's canonical name, as the node route gives it, `projection` is `countries` (the default projection: countries that belong to the United Nations today), `member_count` is the policy's count, and `members` is the link to `GET /api/graph/node/{dcid}/members` for the relation (`members` for a group, `countries` for a region). With `expand: ["members"]`, `members` is a list of `{ref, label}` instead. A group's members come from the resolver's registry and include resolvekit's names, and a region's members take the membership policy's canonical names, as the members route labels them. The largest group is the United Nations at 193 members; "G20" resolves to its 19 country members, and the EU and the African Union are not added to it.

`resolved.near_matches` lists up to three other graph nodes of the requested kinds that share the input's name, in the graph's order, or is `null` when none does. "Georgia" resolves to the country `country/GEO`, with the US state `geoId/13` in `near_matches`. A group, and a text found only by the graph's description fallback, includes none. When `kinds` removes the first match, a node of a requested kind that shares the name answers in its place: one resolves, and up to three are `ambiguous`, sorted by `ref`. Either result lists the removed match in `near_matches`, so `{"texts": ["Georgia"], "kinds": ["place_other"]}` resolves to `geoId/13` with `country/GEO` there.

`not_found.near_matches` lists the candidates a `kinds` filter removed, then up to three rejected hints, one per `ref`. They are hints for a person. A program should pick none by id. `not_held.entity.ref` does not open on `GET /api/graph/node/{dcid}`, which answers `404 node_not_held` for it. The move is the same as for `not_found`: report the gap and do not retry.

`status` is a closed union of the four values above. A client that mirrors this contract by hand should treat an unrecognised `status` as a surfaced failure and not fold it into `not_found` or `not_held`.

#### Resolution pipeline

1. **Component resolve**: `dfo_data_tools.indexes.entity_resolution.resolver.EntityResolver.resolve(texts, kinds=..., code_system=...)` resolves the whole batch in one call: resolvekit matching, the listed-name gate, the description-arc fallback ladder, the code index for the `code` kind, and graph confirmation.
2. **Membership**: A group or region result takes its count, link, members and member names from the membership policy, with no graph read.
3. **Result assembly**: Each resolution maps to a result, index-aligned with the input batch.

One absolute deadline of `GRAPH_RESOLVE_TIMEOUT_SECONDS` covers the resolvekit job and every DCP read. When it passes the request returns `504 timeout`.

#### Request example

```json
{
  "texts": ["Kenya", "Congo", "G7", "North America", "Atlantis Prime"]
}
```

#### Response example

The example omits the `null` members each result includes. The response comes from the app built with the `tests/apis/graph` fixtures (`make_client` and the graph nodes of `test_accept_resolve.py`).

```json
{
  "results": [
    {
      "input": "Kenya",
      "status": "resolved",
      "entity": { "ref": "country/KEN", "label": "Kenya", "kind": "country" },
      "matched": { "text": "Kenya", "as": "name" },
      "reading": "entity"
    },
    {
      "input": "Congo",
      "status": "ambiguous",
      "candidates": [
        { "ref": "country/COD", "label": "Congo [DRC]", "kind": "country" },
        { "ref": "country/COG", "label": "Congo [Republic]", "kind": "country" }
      ]
    },
    {
      "input": "G7",
      "status": "resolved",
      "entity": {
        "ref": "GroupOfSeven",
        "label": "Group of Seven",
        "kind": "group"
      },
      "matched": { "text": "G7", "as": "alias" },
      "reading": "entity",
      "projection": "countries",
      "member_count": 7,
      "members": "/api/graph/node/GroupOfSeven/members?relation=members&projection=countries"
    },
    {
      "input": "North America",
      "status": "resolved",
      "entity": {
        "ref": "northamerica",
        "label": "North America",
        "kind": "continent"
      },
      "matched": { "text": "North America", "as": "name" },
      "reading": "entity",
      "projection": "countries",
      "member_count": 23,
      "members": "/api/graph/node/northamerica/members?relation=countries&projection=countries"
    },
    { "input": "Atlantis Prime", "status": "not_found", "near_matches": [] }
  ]
}
```

With `expand: ["members"]` the G7's `members` is the list of its seven countries:

```json
{
  "results": [
    {
      "input": "G7",
      "status": "resolved",
      "entity": {
        "ref": "GroupOfSeven",
        "label": "Group of Seven",
        "kind": "group"
      },
      "matched": { "text": "G7", "as": "alias" },
      "reading": "entity",
      "projection": "countries",
      "member_count": 7,
      "members": [
        { "ref": "country/CAN", "label": "Canada" },
        { "ref": "country/DEU", "label": "Germany" },
        { "ref": "country/FRA", "label": "France" },
        { "ref": "country/GBR", "label": "United Kingdom" },
        { "ref": "country/ITA", "label": "Italy" },
        { "ref": "country/JPN", "label": "Japan" },
        { "ref": "country/USA", "label": "United States" }
      ]
    }
  ]
}
```

---

### `GET /api/graph/node/{dcid}`

Describes one node under one envelope. Multi-segment DCIDs containing slashes (such as `country/KEN` or `dc/base/UNSD_M49_SubRegion`) are supported via a custom URL path convertor matching `[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*`.

The `dcid` path parameter is capped at 512 characters, published as `caps.max_dcid_chars` on GET /api/graph/capabilities, which is also the cap `GET /api/graph/documentation/{dcid}` and `GET /api/graph/schema/node/{dcid}` enforce. A longer value is refused `400 request_invalid` before any DCP read runs.

`as_of` (an ISO date) dates a group's or region's membership. On a membership that records no dates it is refused `400 request_invalid` at `/as_of`, and any other kind ignores it.

#### Envelope

Every node includes the same members, plus one detail block named for its `kind`. `other` has no block.

| Member        | Content                                                                                                                                                                                                                                                       |
| :------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ref`         | The node's dcid.                                                                                                                                                                                                                                              |
| `label`       | The node's name. For a Provenance, its parent Dataset's name where it has one. For a group, and a region the membership policy has, the membership authority's canonical name, as resolve gives it. `null`, and named in `gaps`, when the graph gives none. |
| `kind`        | One of the 16 kinds below.                                                                                                                                                                                                                                    |
| `types`       | The node's `typeOf` values, as the graph has them.                                                                                                                                                                                                          |
| `description` | The node's prose in the graph. `null` when it has none.                                                                                                                                                                                                       |
| `links`       | Each list relation the node has, mapped to its route on `GET /api/graph/node/{dcid}/members`. `{}` when none.                                                                                                                                                 |
| `gaps`        | The member path of every value this door cannot know. A value it cannot know is `null`. A verified empty list is `[]`.                                                                                                                                        |
| `built_from`  | The build of each table the response read: `dfo_data_tools.indexes.code_index`, `dfo_data_tools.indexes.origin_catalogue`, `coverage_index` or `membership`.                                                                                                                                                |

Every reference is `{ref, label}`, with the dcid in `ref`. A label skips a name equal to its dcid, a junk triple some imports write.

#### Kinds and blocks

The kind comes from `dfo_data_tools.indexes.entity_resolution.kinds.classify`, which resolve calls too, over the same code index and membership policy, so a node has one kind on both routes. It reads, in order, and the first that matches wins: the membership policy (a group it contains is `group`, whatever the graph indicates of the id), `typeOf` (`StatisticalVariable`, `Provenance`, `Source`, `Dataset`), the code index (a code system's graph id, a code row's dcid), the membership policy again (a region it contains is `continent` when resolvekit's UN M49 store classes it a continent, else `subregion`, whatever its graph types: `MembershipPolicy.kind_of`), unit types, the code index's parties (`total` or `residual` parties are `aggregate`), and the resolver's place and organisation types. Anything else is `other`.

| `kind`                                                                  | Block (same name)                                                             | `links`                                    |
| :---------------------------------------------------------------------- | :---------------------------------------------------------------------------- | :----------------------------------------- |
| `stat_var`                                                              | `definition`, `availability`                                                  | `facets`                                   |
| `code_system`                                                           | `property`, `plain_name`, `declarations`, `code_count`                        | `codes`                                    |
| `code`                                                                  | `code_system`, `property`, `code`, `parent`, `synonyms`                       | `children`, when the code has children     |
| `group`                                                                 | `authority`, `as_of`, `effective_date`, `projections`                         | `members`                                  |
| `country`, `continent`, `subregion`, `continental_union`, `place_other` | `contained_in`, `membership` (set for a region the policy has)              | `countries`, for a region the policy has |
| `organisation`, `aggregate`                                             | `roles`                                                                       | none                                       |
| `unit`                                                                  | `unit_class`, `currency`, `currency_noun`, `price_basis`, `changes_magnitude` | none                                       |
| `source`                                                                | the source block                                                              | `datasets`                                 |
| `dataset`, `provenance`                                                 | the source block                                                              | `variables`                                |
| `other`                                                                 | none                                                                          | none                                       |

The source block has `publisher` (the `source` arc's target), `parent` (the `isPartOf` arc's target), `license`, `license_type`, `url`, `source_data_url`, `description_url`, `transformation_logic_url`, `last_data_refresh_date`, `next_data_refresh_date`, `earliest_observation_date`, `latest_observation_date`, `freshness` (`release_frequency`, `release_frequency_label`, `refresh_type`), `data_commons` and `documentation` (the path of the node's source document). `data_commons` is `{id, label}` for the Data Commons that serves an admitted provenance, from the request's origin catalogue with no graph read, and `null` for a provenance the catalogue does not admit, a Dataset or a Source. `id` is `dfo`, `base` or `un_system`. A dcid under `undata/` is read from the UN System Data Commons. The block also includes `licence` and `licence_type`, the preferred spellings, with the same values as `license` and `license_type`. The schema marks `license` and `license_type` deprecated and keeps them for clients that read them.

A membership block (a group's `group`, a region's `membership`) has `authority` (`name`, `version`), `as_of` (the requested date, `null` for today), `effective_date` (the latest membership change on or before that date, `null` for an undated membership) and `projections`: one `{projection, count, complete}` entry for each of `countries`, `other_states`, `territories`, `former_states` and `institutions`. `count` is `null` and the projection is named in `gaps` when the authority does not record it, which applies to `institutions` everywhere. `complete` is `false` when the authority does not record the projection, and when it has the projection only in part (`membership_incomplete`): for a region that covers `former_states`, since UN M49 lists no former state and the declared lists add only the Netherlands Antilles.

An organisation's or aggregate's `roles` are the role properties a node of its types can fill, from the role ranges the graph declares. When that read fails `roles` is `null` with a transient gap.

#### Variable card

A `stat_var` block has the variable's `definition` and its `availability`.

`definition` (`dfo_apis.graph.nodes.card_definition`) names the `population_type`, `measured_property`, `stat_type` and `measure`, the `roles` the variable's observations include (`observationAbout` when it declares none), the publisher's `source_indicator_codes`, its `constraints` as `{property, value}` pairs ordered by property dcid, and `definitions`, the graph's prose for each part in order: the variable's definition, the measure's, then each constraint value's. A World Development Indicators variable's prose (`worldBank/`) leaves out the `series` code its import appends, `(WorldBank Series Code: ...)`, and one whose description is that code alone has none. Each part stays its entry. A variable the code index has takes its shape and constraints from its row. Any other takes them from its graph arcs. No graph node has a measure's definition yet, so `measure` includes the gap `stat_var.definition.measure.definition`.

`availability` (`dfo_apis.graph.nodes.availability`) says where DFO contains observations of the variable, under `scope` `dfo`:

- `summary`: the places covered by kind (`places`), or for a role-bearing variable the entities per role (`entities`), with `first_year`, `last_year`, `sources` and `facets` counts.
- `default`: the facets a data request naming no place, years or facet receives (`dfo_data_tools.materialise.facets.group_facets.group_served`), with their source, unit, measurement method, period, span, `places` and `without_data`. `null` when no facet dispatches such a request.
- `sources`: up to ten sources, each with its `source` (`{ref, label, documentation}`) and `series`. An observation group groups a source's facets by measurement method, period and scaling, and includes its `units` fold (`count`, the two `leading` units by places covered, `more`, and `national_currency` when the units are each covered place's currency) and a `binding` of the `scope.facets` values that request the `series` from Datasets. `more_sources` counts the rest.

A role-bearing DFO variable reads the coverage index's facet summary. Every other variable reads its facet profile. A failed profile read serves `availability: null` with the transient gap `stat_var.availability`, and the response answers `no-store`. A surface with no profile cache serves `availability: null` with the permanent gap `stat_var.availability.not_served`, and the response answers `public`. Spans are unions over places and claim no continuity at any one place.

The request waits for the names of units and methods, the kind of each place and the national currencies until immediately before its deadline. These reads outlive the request and fill their caches, so a later request finds them. Without them, whether a read failed, ran past the deadline or found every DCP-read worker busy, a card leaves those labels `null`, `summary.places` null and no unit folded into `national_currency`, each with a transient gap.

#### Response example (`group`)

The response comes from the app built with the `tests/apis/graph` fixtures (`make_client` over a fake graph that has no node for the group, since a group opens with or without a graph node).

```json
{
  "ref": "GroupOfSeven",
  "label": "Group of Seven",
  "types": [],
  "description": null,
  "links": {
    "members": "/api/graph/node/GroupOfSeven/members?relation=members&projection=countries"
  },
  "gaps": ["group.projections.institutions"],
  "built_from": {
    "code_index": "1be06f70b06f447fbc48644d99f3d023f30bf8987b2ccdf0b82c6ca73228e7e7",
    "membership": "resolvekit 0.1.13, data 2026.10"
  },
  "kind": "group",
  "group": {
    "authority": {
      "name": "resolvekit curated membership",
      "version": "resolvekit 0.1.13, data 2026.10"
    },
    "as_of": null,
    "effective_date": "1976-01-01",
    "projections": [
      { "projection": "countries", "count": 7, "complete": true },
      { "projection": "other_states", "count": 0, "complete": true },
      { "projection": "territories", "count": 0, "complete": true },
      { "projection": "former_states", "count": 0, "complete": true },
      { "projection": "institutions", "count": null, "complete": false }
    ]
  }
}
```

#### Response example (`continent`)

```json
{
  "ref": "northamerica",
  "label": "North America",
  "types": ["Continent"],
  "description": null,
  "links": {
    "countries": "/api/graph/node/northamerica/members?relation=countries&projection=countries"
  },
  "gaps": [
    "continent.membership.effective_date",
    "continent.membership.projections.institutions"
  ],
  "built_from": {
    "code_index": "1be06f70b06f447fbc48644d99f3d023f30bf8987b2ccdf0b82c6ca73228e7e7",
    "membership": "resolvekit 0.1.13, data 2026.10"
  },
  "kind": "continent",
  "continent": {
    "contained_in": [],
    "membership": {
      "authority": {
        "name": "UN M49 regions as declared",
        "version": "resolvekit 0.1.13, data 2026.10"
      },
      "as_of": null,
      "effective_date": null,
      "projections": [
        { "projection": "countries", "count": 23, "complete": true },
        { "projection": "other_states", "count": 0, "complete": true },
        { "projection": "territories", "count": 18, "complete": true },
        { "projection": "former_states", "count": 1, "complete": false },
        { "projection": "institutions", "count": null, "complete": false }
      ]
    }
  }
}
```

#### Response example (`stat_var`)

The response comes from the app built with the variable-card fixtures of `tests/apis/graph/reads/test_node_card.py`, with a population type, a measured property and a statistical type added to the variable's node. The example keeps the first of the source's two observation groups.

```json
{
  "ref": "GDP_Nominal",
  "label": "GDP, current prices",
  "types": ["StatisticalVariable"],
  "description": "Gross domestic product at current prices.",
  "links": { "facets": "/api/graph/node/GDP_Nominal/members?relation=facets" },
  "gaps": [
    "stat_var.definition.stat_type.label",
    "stat_var.definition.measure"
  ],
  "built_from": {
    "code_index": "1be06f70b06f447fbc48644d99f3d023f30bf8987b2ccdf0b82c6ca73228e7e7",
    "origin_catalogue": "restrictive-catalogue-6fde3fb68115",
    "coverage_index": "test-coverage-stamp-build"
  },
  "kind": "stat_var",
  "stat_var": {
    "definition": {
      "population_type": {
        "ref": "EconomicActivity",
        "label": "Economic activity"
      },
      "measured_property": { "ref": "gdp", "label": "gross domestic product" },
      "stat_type": { "ref": "measuredValue", "label": null },
      "measure": null,
      "roles": ["observationAbout"],
      "source_indicator_codes": [],
      "constraints": [],
      "definitions": [
        {
          "of": { "ref": "GDP_Nominal", "label": "GDP, current prices" },
          "text": "Gross domestic product at current prices."
        }
      ]
    },
    "availability": {
      "scope": "dfo",
      "summary": {
        "places": { "country": 2 },
        "entities": null,
        "first_year": "2000",
        "last_year": "2020",
        "sources": 1,
        "facets": 2
      },
      "default": {
        "facets": ["fUSD"],
        "source": {
          "ref": "provenance/IMFWorldEconomicOutlook",
          "label": "provenance/IMFWorldEconomicOutlook",
          "documentation": "/api/graph/documentation/provenance/IMFWorldEconomicOutlook"
        },
        "unit": { "ref": "CurrencyUSD", "label": "US dollars" },
        "measurement_method": null,
        "observation_period": "P1Y",
        "first_year": "2000",
        "last_year": "2020",
        "places": 2,
        "without_data": 0
      },
      "sources": [
        {
          "source": {
            "ref": "provenance/IMFWorldEconomicOutlook",
            "label": "provenance/IMFWorldEconomicOutlook",
            "documentation": "/api/graph/documentation/provenance/IMFWorldEconomicOutlook"
          },
          "places": { "country": 2 },
          "entities": null,
          "first_year": "2000",
          "last_year": "2020",
          "facets": 2,
          "series": [
            {
              "measurement_method": null,
              "observation_period": "P1Y",
              "scaling": null,
              "first_year": "2000",
              "last_year": "2020",
              "places": 2,
              "observations": 42,
              "units": {
                "count": 1,
                "leading": [
                  { "ref": "CurrencyUSD", "label": "US dollars", "places": 2 }
                ],
                "more": 0,
                "national_currency": null
              },
              "binding": {
                "provenance": "provenance/IMFWorldEconomicOutlook",
                "measurementMethod": null,
                "unit": "CurrencyUSD"
              }
            }
          ]
        }
      ],
      "more_sources": 0
    }
  }
}
```

#### Property allowlist

Reads retrieve a fixed property allowlist to avoid oversized properties such as polygon geometries (`dfo_apis.graph.operations.node.ALLOWLIST`):

```python
(
    "typeOf",
    "name",
    "description",
    "definition",
    "populationType",
    "measuredProperty",
    "observationProperties",
    "constraintProperties",
    "sourceIndicatorCode",
    "license",
    "licenseType",
    "source",
    "sourceReleaseFrequency",
    "automaticRefreshType",
    "url",
    "sourceDataUrl",
    "descriptionUrl",
    "dataTransformationLogic",
    "lastDataRefreshDate",
    "nextDataRefreshDate",
    "earliestObservationDate",
    "latestObservationDate",
    "isPartOf",
    "provenanceCategory",
    "containedInPlace",
    "iso4217AlphaCode",
)
```

A missing node answers `404 node_not_held`. A group the membership policy has opens with or without a graph node.

---

### `POST /api/graph/nodes`

Reads up to 50 nodes in one request, as at most one executor job. A client that needs several nodes at once sends them here: parallel `GET /api/graph/node/{dcid}` calls each take a worker of the shared pool (`GRAPH_NODE_POOL_SIZE`, 4 by default).

The door makes one allowlisted arc read for every distinct dcid, classifies each returned node, then makes one batched name read for the label targets, skipped when none has a target. Every `stat_var` in the request takes one facet profile read. Each entry is the body `GET /api/graph/node/{dcid}` returns for that dcid. A dcid the graph does not have gets `{ref, status: "not_held"}` where the GET route answers `404 node_not_held`.

The door keeps each entry it builds with no transient gap (`dfo_apis.graph.reads.node_cache`), up to `GRAPH_NODE_ENTRY_CACHE_SIZE` entries, keyed by the graph generation, the code index, origin catalogue, coverage and membership builds, and the dcid. An entry is stored under the builds its `built_from` names, and expires with its generation's cache lifetime. A batch reads only the dcids it misses there, so a repeat of a batch within one generation and set of builds does not make any graph read. A GET without `as_of` reads and fills the same entries. A GET with `as_of` always reads. A generation change clears them.

#### Request constraints

- `dcids`: array of 1 to 50 dcids, published as `caps.max_node_batch_dcids` on GET /api/graph/capabilities. Each matches the GET route's path syntax (`[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*`) and its 512-character ceiling. A list outside these bounds, a malformed dcid, or an extra key is refused `400 request_invalid` before any DCP read runs.

```json
{ "dcids": ["country/KEN", "country/XYZ"] }
```

#### Response

`nodes` is index-aligned with `dcids`, and a repeated dcid repeats its entry. The response comes from the app built with `make_client` and a fake graph with `country/KEN` and `africa`.

```json
{
  "nodes": [
    {
      "ref": "country/KEN",
      "label": "Kenya",
      "types": ["Country"],
      "description": null,
      "links": {},
      "gaps": [],
      "built_from": {
        "code_index": "1be06f70b06f447fbc48644d99f3d023f30bf8987b2ccdf0b82c6ca73228e7e7"
      },
      "kind": "country",
      "country": {
        "contained_in": [{ "ref": "africa", "label": "Africa" }],
        "membership": null
      }
    },
    { "ref": "country/XYZ", "status": "not_held" }
  ]
}
```

---

### `GET /api/graph/node/{dcid}/members`

Lists what belongs to a node under one `relation`. The route must be mounted ahead of `GET /api/graph/node/{dcid}`, whose dcid convertor accepts slashes and would otherwise take `<dcid>/members` as one dcid. A node's `links` and a resolve result's `members` give the route with its `relation`.

| `relation`  | Node                      | Items                                                                         | Owner                                          | Order    |
| :---------- | :------------------------ | :---------------------------------------------------------------------------- | :--------------------------------------------- | :------- |
| `codes`     | a code system's graph id  | the system's codes, `{ref, label, code, parent}`                              | code index                                     | code     |
| `children`  | a code                    | the code's direct children, same items; a leaf answers an empty list          | code index                                     | code     |
| `datasets`  | a source                  | the source's upstream Datasets. A provenance with no Dataset is its entry | origin catalogue, through the source index     | dcid     |
| `variables` | a Dataset or a Provenance | the variables the code index or the origin catalogue's variable table lists under it | code index provenance map and origin catalogue | dcid     |
| `members`   | a group                   | the group's members under a projection and an `as_of` date                    | membership policy                              | dcid     |
| `countries` | a region                  | the region's countries under a projection                                     | membership policy                              | dcid     |
| `facets`    | a stat var                | the variable's facets, each as the card's `series` reads them                   | facet profile and coverage index               | facet id |

#### Parameters

- `relation`: required.
- `limit`: items per page, a whole number from 1 to 1000 (`MEMBERS_PAGE_MAX`); default 200 (`MEMBERS_PAGE_DEFAULT`). It accepts what a declared `int` query parameter accepts, pydantic's whole-number spellings such as ` 2 `, `+2`, `02`, `2.0` and `1_000`. Any other value, `1.5` and `abc` included, is refused at `/limit`.
- `cursor`: the `next_cursor` of the previous page. The cursor is opaque, bound to the node, relation, projection, `as_of` date, order, the revision of the sort keys and, for `facets`, the filter values. It continues after the last item's sort key, with the dcid breaking ties, so a page read after a rebuild repeats no item and skips none present in both builds. A cursor that does not decode or belongs to another walk is refused at `/cursor`.
- `projection`: for `members` and `countries` only, one of `countries` (the default), `other_states`, `territories`, `former_states` or `institutions`. Any other relation refuses it at `/projection`.
- `as_of`: for `members` and `countries` only, an ISO date. An undated membership (every region, and the 20 groups whose authority records no dates) refuses it at `/as_of`.
- `source`, `unit`, `measurement_method`: for `facets` only, filter the facets by provenance, unit and measurement method dcid. An empty `measurement_method` selects the facets that state no method. Any other relation refuses a filter at its name.

#### Page

`ref`, `relation`, `projection` and `as_of` echo the walk. `items` has the page. `next_cursor` is `null` when the page ends the list. `complete` is true when the walk reached the end of a list the owner provides in full, and `total` is the list's length, `null` where the list is partial. `gaps` has the code of each way the list is partial and `built_from` names the build of each table the list read.

Items include the owner's label: the code index's for codes, the catalogue's for Datasets, and the membership authority's canonical name for members. A `variables` page takes its labels from one batched graph name read on the DCP-read executor under `GRAPH_NODE_TIMEOUT_SECONDS`. A label is `null` where its owner has no name. A `facets` item is `{ref, label, source, unit, measurement_method, observation_period, scaling, first_year, last_year, observations, places}`, where `ref` is the facet id, a hash of the facet's metadata.

Gaps on a list:

- `membership_incomplete`: the authority has the projection only in part. The page is `complete: false`.
- `projection_not_recorded`: the authority records no members for the projection (`institutions`). The page has no items.
- `variables_not_indexed`: a Provenance of the Dataset belongs to no dataset with an entry in the code index, and the origin catalogue's variable table does not list any variable under it (`Catalogue.provenance_variables`).
- `labels_not_read`: the label read failed, ran past the deadline or found every DCP-read worker busy, and the labels are `null`.
- `facets_not_read`: the variable's facet profile could not be read. The page lists nothing.
- `facets_not_served`: the surface reads no facet profiles, because it has no profile cache. The page lists nothing. The gap is permanent.
- `stat_var.availability.countries_only`: the variable's default place scope fell back to the countries with data, as on its card, so each facet's `places` counts countries only. The gap is permanent.

A page with `labels_not_read` or `facets_not_read` answers `no-store`.

#### Refusals

- `400 request_invalid` with a pointer: `/cursor`, `/relation` (the node exists and has no such list), `/projection`, `/as_of`, `/limit`, a filter name, or `/dcid` for a dcid over 512 characters.
- `404 node_not_held` at `/dcid` for a dcid absent from the deployment, as the node route answers it. A group or region present in the membership policy is available with or without a graph node, so it answers `400` at `/relation` for a relation it lacks. The membership policy is read only when a list is refused.
- `503 service_unavailable` when the surface has published no membership policy, or when a `facets` request's node types were not read by the deadline.

#### Response example (`codes`)

The response comes from the app built with `make_client` and no graph nodes, since the code index is in process.

```json
{
  "ref": "CRSPurposeCodeEnum",
  "relation": "codes",
  "projection": null,
  "as_of": null,
  "items": [
    {
      "ref": "CRSPurposeCode100",
      "label": "social infrastructure and services",
      "code": "100",
      "parent": null
    },
    {
      "ref": "CRSPurposeCode110",
      "label": "education",
      "code": "110",
      "parent": "CRSPurposeCode100"
    }
  ],
  "next_cursor": "eyJiIjoiZTI0MTM0NGY5MGQyMjM0NCIsImsiOiIxMTAiLCJkIjoiQ1JTUHVycG9zZUNvZGUxMTAifQ",
  "complete": false,
  "total": 289,
  "gaps": [],
  "built_from": {
    "code_index": "1be06f70b06f447fbc48644d99f3d023f30bf8987b2ccdf0b82c6ca73228e7e7"
  }
}
```

#### Response example (`countries`, a partial projection)

```json
{
  "ref": "northamerica",
  "relation": "countries",
  "projection": "former_states",
  "as_of": null,
  "items": [{ "ref": "country/ANT", "label": "Netherlands Antilles" }],
  "next_cursor": null,
  "complete": false,
  "total": null,
  "gaps": ["membership_incomplete"],
  "built_from": { "membership": "resolvekit 0.1.13, data 2026.10" }
}
```

#### Response example (refusal)

```json
{
  "type": "/codes/request_invalid",
  "title": "Bad Request",
  "status": 400,
  "detail": "'CRSPurposeCodeEnum' has no children list",
  "code": "request_invalid",
  "pointer": "/relation",
  "trace_id": "0250cb03b740477893161f485abc825c",
  "capability_version": "graph_<token>",
  "retryable": false
}
```

---

### `GET /api/graph/roots`

Names where to start listing: each code system with its code count (`code_systems`), each group (`groups`) and region (`regions`) with its member count under the default projection, and each source with its Dataset count (`sources`). Each entry is `{ref, label, count}`, each list is ordered by dcid, and `built_from` names the builds of the code index, origin catalogue and membership. A refusal `503 service_unavailable` follows an unpublished membership policy.

The example keeps the first entry of each list. The response comes from the app built with `make_client` and the restrictive test catalogue.

```json
{
  "code_systems": [
    { "ref": "CRSCooperationModalityEnum", "label": "modality", "count": 35 }
  ],
  "groups": [
    { "ref": "EuropeanUnion", "label": "European Union", "count": 27 }
  ],
  "regions": [
    {
      "ref": "AustraliaAndNewZealand",
      "label": "Australia and New Zealand",
      "count": 2
    }
  ],
  "sources": [
    {
      "ref": "dc/s/BankForInternationalSettlementsBis",
      "label": "Bank for International Settlements (BIS)",
      "count": 0
    }
  ],
  "built_from": {
    "code_index": "1be06f70b06f447fbc48644d99f3d023f30bf8987b2ccdf0b82c6ca73228e7e7",
    "origin_catalogue": "restrictive-catalogue-6fde3fb68115",
    "membership": "resolvekit 0.1.13, data 2026.10"
  }
}
```

---

### `GET /api/graph/variables`

Lists every `StatVar` DFO Search serves, one item per `StatVar` in dcid order. The list is the set `GET /api/search/catalogue` counts as `indicators` (`dfo_data_tools.indexes.series_coverage.served_variables.served_variables`). It has the variables the origin catalogue attributes to the DFO, base Data Commons and UN System origins, and the coverage variables with an observation on a facet of an admitted provenance, less the withheld ones. The unfiltered `total` equals that count for the catalogue build and graph release the request binds, and `complete` speaks for that inventory under the builds `built_from` names. Search can also admit a base Data Commons indicator through a live lookup, and the inventory does not list such a variable. The route reads no graph: it builds every row once per catalogue build, graph release, coverage build, code index and UN switch (`dfo_data_tools.indexes.series_coverage.served_variables.variable_rows`), on a worker thread, with the source index lists it reads. Concurrent requests under one set of builds share one build. Running builds are kept apart from the last two finished builds asked for, so a running build never evicts a finished one, and during a swap requests bound to the old builds and to the new ones each find theirs. A failed build is not kept. Each page is selected, encoded and gzip-encoded on a worker thread, and the 64 filtered lists requested most recently are kept for the next page of their walk. A live surface builds the rows of the builds it binds at startup (`warm_variables`), and a later build makes its rows on its first request. The server rebuilds when its bound catalogue, coverage or code index changes. The origin catalogue's background refresh, run on a request, checks for a new build at most once every 300 s (`ORIGIN_CATALOGUE_RECHECK_SECONDS`). Pages revalidate on every request and the Parquet table caches for 60 s, so a client sees a new build within a minute of the server's swap. On the dfo-dev build of 207,678 statistical variables the rows and the Parquet table below build in about 1 s on a laptop and use about 34 MB.

#### Parameters

- `origin`: one of `dfo`, `data_commons` or `un`. Keeps that origin group's statistical variables. Any other value is refused at `/origin`.
- `source`: a source dcid `GET /api/graph/sources` lists. Keeps the statistical variables naming it in `sources`, those any of its Datasets has.
- `dataset`: a Dataset ref, a value an item's `datasets` has. Keeps the statistical variables naming it. A Dataset ref is a source-index entry, a Dataset or a Provenance with no Dataset, as `GET /api/graph/sources` and the members route's `datasets` list name it, unless the entry has some member provenances of a declared code index Dataset and not all of them (`dfo_data_tools.indexes.series_coverage.served_variables.split_dataset`). The code index records which variables a declared Dataset has and not which member has each, so such an entry is no ref, and its variables are listed under the declared Dataset's id, as `GET /api/graph/node/{dcid}/members?relation=variables` lists them and refuses the entry. A base Data Commons Dataset has the statistical variables with data at the catalogue's scan places, which can be fewer than the graph has for it. A DFO Dataset has what `GET /api/graph/node/{dcid}/members?relation=variables` lists for it, and the coverage variables on its facets.
- `limit`: items per page, a whole number from 1 to 5000 (`VARIABLES_PAGE_MAX`), default 1000 (`VARIABLES_PAGE_DEFAULT`). It accepts what a declared `int` query parameter accepts, pydantic's whole-number spellings such as ` 2 `, `+2`, `02`, `2.0` and `1_000`. Any other value, `1.5` and `abc` included, is refused at `/limit`.
- `cursor`: the `next_cursor` of the previous page, bound to the filters and the page's `listing` and continuing after the last item's dcid. A cursor issued under another listing is refused at `/cursor`, before the filters are read, so a walk whose filter names a ref the new listing lacks is refused there too. A client restarts the walk when `/cursor` refuses or `listing` changes.

The filters combine.

#### Page

`items` has the page. Each item is `{ref, label, origins, datasets, sources}`, with the `StatVar`'s dcid, its name, the origin groups serving it, the sorted Dataset refs with it, each a source-index entry that is a ref, or the code index's Dataset id where no one ref has every member provenance, and each a value `dataset` takes, and the sorted sources `GET /api/graph/sources` lists the refs' source-index entries under, each a value `source` takes. `label` comes from memory, from the UN tables' names for a UN variable, else the bound release's or the arc tables' arcs (`Catalogue.held_arcs`). It is `null` where its owner has no name, and where no in-memory table has the variable. `next_cursor`, `complete`, `total`, `gaps` and `built_from` read as on the members route. `built_from` names the `dfo_data_tools.indexes.origin_catalogue`, `coverage_index` and `dfo_data_tools.indexes.code_index` builds, and `dfo_data_tools.release`, the id of the graph release whose arcs give the labels, each a string. `origins_served` lists the origin groups the deployment serves, in the order `dfo`, `data_commons`, `un`, as the Parquet table's `origins_served` metadata does. It has no `un` with the UN origin off. The UN switch is part of the build key but no table build, so `built_from` cannot show it, and two listings that differ only in the switch differ in `origins_served`. `listing` names the listing the page read. It is the digest the `GET /api/graph/variables/table` `ETag` names for the same build (`Variables.digest`), the sha256 hex of the Parquet bytes. The digest covers the rows and the table's `sources_held`, `datasets_held`, `origins_served` and `built_from` metadata, so two instances naming the same builds whose packaged source registries differ answer different listings. A walk reads one listing while every page's `listing` stays the same.

Gaps:

- `labels_not_held`: the list has a `StatVar` no in-memory table names, such as a coverage variable no arc table has, so its label is `null`. The list stays complete. It describes the build, so every filtered page includes it exactly when the unfiltered list does, whether or not a kept row is unlabelled.
- `origin_not_served`: `origin=un` on a deployment with the UN origin off. The page has no items, `complete: false` and `total: null`, and includes the build's gaps before this one.

Every page answers `public, no-cache` with an `ETag`, so a cache revalidates each page, and a walk restarted after a build change never meets a cached page of the old listing. Any origin may read the route: a `GET` answers `Access-Control-Allow-Origin: *` and exposes `ETag`, and a preflight allows `If-None-Match`. During a rollout, or until every instance has refreshed after a build change (up to about six minutes), instances can serve different listings, so a walk can meet a refused cursor more than once, and a client waits and restarts.

#### Refusals

- `400 request_invalid` at `/origin`, `/limit`, `/cursor` (a cursor that does not decode or was issued under other filters or another listing), or `/dataset` for a member provenance of a Dataset or a source-index entry that is no Dataset ref, naming the Dataset that lists its variables.
- `404 node_not_held` at `/source` or `/dataset` for a source or ref the origin catalogue does not list.
- `404 not_found` with `cause.code` `origin_not_served` where the deployment's catalogue is not a loaded `CatalogueSnapshot`, as the origin usage routes refuse.

#### Response example (`origin=un&limit=1`)

The response comes from the app `tests/apis/graph/doors/test_variables_door.py` builds over the origin catalogue sample build.

```json
{
  "items": [
    {
      "ref": "undata/who/MORT_U5_RATE",
      "label": "Under-five mortality rate",
      "origins": ["un"],
      "datasets": ["undata/p/WHO"],
      "sources": ["undata/p/WHO"]
    }
  ],
  "next_cursor": "eyJiIjoiNDg4MTNhODgzODcxN2FkMSIsImsiOiJ1bmRhdGEvd2hvL01PUlRfVTVfUkFURSIsImQiOiJ1bmRhdGEvd2hvL01PUlRfVTVfUkFURSJ9",
  "complete": false,
  "total": 2,
  "gaps": ["labels_not_held"],
  "built_from": {
    "origin_catalogue": "build-a",
    "coverage_index": "coverage-0",
    "code_index": "4cca1fe7ac6b4a9c7b91f7d445f7917f77ae0dac6d6bf8200d68fbc364b2ceb5",
    "graph_release": "99b05c3daac4562f228fd4862711fa900b55746ebe0589064c607327b8c11ed8"
  },
  "origins_served": ["dfo", "data_commons", "un"],
  "listing": "b03e423d70eacc39be160c995cb0a01cd45aa8681c1500152156fb8774de4529"
}
```

---

### `GET /api/graph/variables/table`

Answers the whole unfiltered list of `GET /api/graph/variables` as one Parquet file, `application/vnd.apache.parquet`, with `Cache-Control: public, max-age=60`, `Vary: Accept-Encoding, Origin` and the weak `ETag` `W/"{digest}"`, where `digest` is the lowercase sha256 hex of the file's identity bytes. The body is gzip-encoded for a client that accepts gzip where gzip is smaller, and both encodings include the same `ETag`, so a client checks the decoded body against it. A request whose `If-None-Match` names the digest, with or without `W/`, or is `*`, answers `304` with the same `ETag`, `Cache-Control` and `Vary` and no body. A client keeps the file by digest and sends it back in `If-None-Match`. The cache lifetime is a minute, so a client sees a new build within a minute.

The body and the digest naming it arrive in one response, so no request can meet an instance on another build.

Any origin may read the route: a `GET` answers `Access-Control-Allow-Origin: *` and exposes `ETag`, and a preflight allows `If-None-Match`. The other graph routes answer only the origins `DFO_CORS_ORIGINS` lists.

The file is built with the rows, from the same builds, and stored in memory beside them (`dfo_apis.graph.nodes.variables_table`). It has one row per `StatVar` in dcid order, the rows the JSON route pages, in these columns:

| Column | Type | Contents |
|---|---|---|
| `stat_var` | string | the item's `ref` |
| `name` | string, nullable | the item's `label` |
| `origins` | list<string> | the item's `origins` |
| `datasets` | list<string> | the item's `datasets` |
| `sources` | list<string> | the item's `sources` |

The key-value metadata has `built_from` (a JSON object, as on the JSON route), `gaps` (a JSON array of the gaps the unfiltered JSON route answers, `labels_not_held` where a row's label is `null` because no in-memory table names it), `origins_served` (a JSON array of the origin groups the deployment serves, in the order `dfo`, `data_commons`, `un`), `sources_held` and `datasets_held` (JSON arrays, sorted, of every source dcid and Dataset ref the JSON route's `source` and `dataset` filters accept, so a source-index entry that is no Dataset ref is absent, where any other ref answers 404 `node_not_held` and a valid ref with no named row is a filter with no rows) and `complete` (`true`). The table is unfiltered, so a client filters `origins`, `datasets` and `sources` itself, keeping the rows the JSON route's `origin`, `dataset` and `source` keep. With the UN origin off, `origins_served` is `["dfo", "data_commons"]`, and a client filtering to `un` answers as `origin=un` does, with no rows, `complete: false` and the gap `origin_not_served`. The file is Parquet with Snappy compression and dictionary-encoded columns, which hyparquet and pyarrow both read. On the dfo-dev build it is 5.1 MB, or 3.5 MB with gzip. Every writer option is pinned, so every instance of one image writes identical bytes for identical rows and a digest one instance gave revalidates on another bound to the same builds.

#### Refusals

- `404 not_found` with `cause.code` `origin_not_served`, on both routes, where the deployment's catalogue is not a loaded `CatalogueSnapshot`.

---

### `GET /api/graph/documentation/{dcid}`

Assembles one source's documentation document, in the field names below. `dcid` accepts either a `Dataset` dcid (the catalogue's grain, see below) or a `Provenance` dcid: a Provenance with a parent Dataset climbs to it and rolls up across every one of that Dataset's children, not only the given node alone; a Provenance with no parent (an orphan, e.g. the ONE-minted `provenance/OECDCreditorReportingSystem`) is treated as its single child. A `Source` dcid (the publishing organisation, e.g. `dc/s/WorldBank`) is refused `400 request_invalid`: this door documents a publication, not a publisher. A UN System Data Commons agency provenance (`undata/p/SDG`) is read from the UN deployment and documents that agency alone.

The response answers `public, max-age=300` with an `ETag` over its body, or `no-store` when it asked for coverage facts while the coverage index was unreadable. An unreadable index can answer on a later read.

`licence` is the source's licence block, the preferred spelling. `license` has the same block, and the schema marks it deprecated and keeps it for clients that read it. `gaps` names the block's paths as `license.*`, and the rules below name them the same way.

The graph's three-level chain is **Source** (the publishing organisation) -> **Dataset** (the publication, e.g. "World Development Indicators") -> **Provenance** (one import). Several Provenance nodes often share one Dataset (two ACS subject tables, two GeoBoundaries country imports), so the catalogue this door serves lists Dataset nodes, and the documentation document is assembled by rolling up the Provenance nodes beneath one.

#### Roll-up rules

- A Dataset's children are the `Provenance` nodes that name it in `isPartOf` and that the request's origin catalogue admits. A withheld or excluded child counts towards no member. A Dataset with no admitted child answers `404 node_not_held`, since the source index does not list any entry for it. A Provenance's parent Dataset is its first `isPartOf` parent typed `Dataset`. A Provenance whose parents are all something else (a Source, a `ProvisionalNode`, a node the graph does not have) is an orphan. A Provenance the origin catalogue lists as its entry (its row names no Dataset, as for every UN agency) is documented as its single child, whatever its `isPartOf` parents, so the page matches its card.
- `details.description`, `details.source_url`, `license.type`, `license.update_cadence` and `scope_and_units.years_covered` come from `dfo_data_tools.indexes.origin_catalogue.serving.card_facts.card_facts_of`, the function the catalogue job computes the source index's card facts with (see `GET /api/graph/sources`).
- `details.name_of_source`, `details.source_url`, `details.publisher` read from the Dataset node directly, no roll-up. `source_url` falls back to the sole child's `url` when the Dataset has exactly one child and no Dataset-level value. `name_of_source` falls back to the given node's `name` for an orphan, or when the resolved Dataset includes none; both reads apply the same self-referential-name guard `publisher` uses on the plain node door (above). A `name` value equal to its dcid is never served, falling through to the next name in the chain instead.
- `details.source` and `details.data_commons` come from the request's origin catalogue. `source` is the provenance table's source (`{ ref, label }`, the registry's name for the `Source` node; for a UN agency, the agency provenance itself) and `data_commons` its Data Commons (`{ id, label }`). A Provenance dcid uses its catalogue row. A Dataset dcid uses its admitted children's rows and serves each when they share one value; otherwise it is `null` and gapped, so a Dataset whose children sit under two sources serves `details.source` `null`.
- `license.last_update` is the max across every value every child asserts for `lastDataRefreshDate`, flattened across children; `license.next_expected_update` is the min across `nextDataRefreshDate`, same flattening. A child that asserts the same property twice contributes both values, not only whichever the graph returned first.
- `license.type` and `license.update_cadence` return the value only when every child asserts exactly one value for the property and all children's values agree. A child without a value empties the field the same as an outright cross-child conflict does. A value from one declaring child does not describe a publication where the rest are silent, and the path joins `gaps`. `license.type` is the label of the agreed `licenseType` node, its `name` in the graph (e.g. `Creative Commons Attribution License` for `CreativeCommonsAttributionLicense`), or its dcid when the graph has no name for it (`dfo_data_tools.indexes.origin_catalogue.serving.card_facts.licence_labels_of`). One further node read fetches the name. `license.update_cadence` converts `sourceReleaseFrequency`'s ISO 8601 duration token the same way `freshness.release_frequency_label` already does on the plain node door (`dfo_data_tools.materialise.reads.cadence`).
- `details.citation` (`licenseAttribution`), `details.source_data_url` (`sourceDataUrl`, the file the pipeline downloads) and `license.url` (`license`, the licence text on the publisher's site) follow the same every-child-agrees rule as `license.type` and serve the stored value unchanged. Datasets have no Dataset-level `sourceDataUrl` or `license`, so both come from the children. `details.source_url` is the publisher's landing page.
- `details.description` is `null` on any Dataset with more than one child. No honest roll-up exists. A single-child Dataset (including an orphan's degenerate one-child case) serves that one child's `description`.
- `scope_and_units.years_covered` is the earliest `earliestObservationDate` across every child that includes one, joined to the latest `latestObservationDate` across every child that includes one, as `"{start}-{end}"` (e.g. `"1973-2024"`). `null` when no child includes either property, present on about 6.7% of provenances in the dev graph's random sample. `scope_and_units.countries` is permanently `[]`: no graph structure answers "which countries does this source cover" for a general source. See `dfo_data_tools.materialise.reads.provenance_doc`'s docstring, "On scope_and_units.countries", for the evidence and what would unblock it.
- `scope_and_units.currencies` lists, sorted, the ISO 4217 code of every currency (e.g. `["EUR", "USD"]`) that a coverage `series`' facet includes as its `Currency` unit, across all of the document's Provenances (the given orphan, or every child of the Dataset). It reads `dfo_data_tools.indexes.series_coverage.index.CoverageIndex.provenance_currencies`. Only facets the coverage rows use count, the same `series` `granularity` reads, so facet metadata no `series` uses does not add any currency. A Provenance with no currency-valued `series` or no coverage rows adds none. When no Provenance includes a currency, the list is `[]` and the path `scope_and_units.currencies` is gapped.
- `scope_and_units.granularity` is computed from the same coverage index (`dfo_data_tools.indexes.series_coverage.index.CoverageIndex.provenance_shapes`), e.g. `"Annual, by provider and recipient"`. It is served when every one of the document's Provenances has coverage `series` and together they share exactly one observation period that `dfo_data_tools.materialise.reads.cadence` labels (`P1Y` reads `Annual`) and the union of their variables' role axes is the flow pair, origin and destination, named by `dfo_data_tools.platform.vocabulary.declared_roles.axis_noun` in that order. The union is the finest granularity, so a Provenance with one-role totals beside by-creditor variables reads as a two-axis source. A Provenance without coverage rows, two periods, an observation group without a period, an unlabelled period token, a union of one axis, or a role outside the two flow axes serves `null`.
- Both coverage facts see only role-bearing observation groups. The release builder (`dfo_data_tools.release.parts.coverage`) keeps `series` whose variable declares one or two `observationProperties` roles: a two-role observation group with its provider and recipient, and a one-role observation group with its entity as recipient and no provider. It drops `series` keyed by `observationAbout` alone. A Provenance without coverage rows does not add any currency and makes `granularity` `null`. A Provenance that has both kinds is described by its role-bearing observation groups only, so a currency or period that appears only in its `observationAbout` observation group is not seen.
- Both facts come from the coverage view of the release bound to the request, so a release swap never mixes two releases in one document. A failure reading that snapshot logs one WARNING naming the Provenance dcids and serves both facts empty. A failure deriving one fact logs a WARNING naming the Provenance dcids and serves only that fact empty. The request succeeds in every case.

#### Documents

`transformation_log`, `version_history`, `methodology.description` and `data_notes` come from four Markdown documents on the sole child Provenance: `dataTransformationDescription`, `dataTransformationChangelog`, `sourceMethodologyDescription` and `dataNotes`. The pipeline stores each document MCF-escaped; this door decodes it and parses it against its template with `dfo_provenance_docs`, whose README states the templates. A Dataset with several children serves all four empty, with no error. Text members include CommonMark, with a paragraph's soft-wrapped lines joined by one space.

- `transformation_log` has one entry per `##` step, with `transformation` the heading and `description` the step's body.
- `version_history` has one entry per `## YYYY-MM-DD <title>` release, newest first. Each has a `date`, a `title`, and `changes`, and each change has a `kind` (`added`, `changed`, `deprecated`, `removed`, `fixed` or `security`, from its `###` group) and a `note`.
- `methodology.description` is the whole methodology document.
- `data_notes` has one entry per bullet of the notes document.

A stored document longer than six characters per byte of `dfo_provenance_docs.MAX_DOCUMENT_BYTES` (the longest escaped form of the largest document the grammar accepts) is refused before decoding, with reason `document_too_large` and `line` `null`. A document that is refused, fails to decode or breaks its template, or a node with two distinct values of one document property, leaves its member empty and named in `gaps`, and adds one `document_errors` entry: `member` (the wire path), `line` (1-based in the decoded document, or `null`), and `reason` (a `dfo_provenance_docs.DocumentErrorReason` value, or `conflicting_values`). The rest of the document is still served. `document_errors` is always present, `[]` when every document parsed.

#### `usage`

`usage.api_access` and `usage.python` are `null` for every `dcid` (`dfo_apis.graph.nodes.usage.usage_document`). The document generates no code sample. `GET /api/graph/node/{dcid}/members?relation=variables` lists the variables DFO indexes under a Dataset or a Provenance. The code index keys variables by dataset, so each Provenance of a Dataset is read as the dataset it is a member of (`CodeIndex.dataset_of`), and a member provenance of a declared dataset answers `400 request_invalid` at `/relation`, its detail naming the dataset whose list has its variables.

#### Reads

A document costs at most five bounded reads: the node's identity arcs, its parent Dataset when the given node is a Provenance with one, the Dataset's children via the reverse `isPartOf` arc filtered to `{typeOf:Provenance}`, one batched read covering the publisher's name and every child's roll-up properties, and the name of the agreed `licenseType` node when every child names the same one. An orphan Provenance is read in that batch as its sole child. The batch requests `description`, `url` and the four document properties only when there is exactly one child, and `name` only when there is a publisher, so a many-child Dataset never transfers them. Live-verified against `dc/d/UsCensusBureau_AmericanCommunitySurveyAcs`: 61 Provenance children returned in one page, no `nextToken`. A document already in the route's cache does not cost any read.

#### `gaps`

`gaps` and `document_errors` sit beside the document's eight members. `gaps` lists every member path that is `null`/`[]` in this particular response, by dotted path, in the order the members are declared (e.g. `"details.citation"`, `"scope_and_units.countries"`). A scalar this door cannot answer serves `null`, and an absent array serves `[]`. `scope_and_units.countries` and both `usage` entries ship `null`/`[]` for every source: countries has no source in this reader, and the `usage` pair for the reason `#usage` above records. These unconditional gaps are published on `GET /api/graph/capabilities` as `source_document_gaps`, so a caller can discover them without fetching a live document. Every other member is named in `gaps` only for the source it came back empty for.

#### Response example

```json
{
  "details": {
    "name_of_source": "OECD Creditor Reporting System (CRS)",
    "publisher": "Organisation for Economic Co-operation and Development (OECD)",
    "source": {
      "ref": "dc/s/OrganisationForEconomicCo-operationAndDevelopmentOecd",
      "label": "Organisation for Economic Co-operation and Development (OECD)"
    },
    "data_commons": { "id": "dfo", "label": "Development Finance Observatory" },
    "description": null,
    "source_url": "https://data-explorer.oecd.org/vis?tm=crs&pg=0&snb=30&df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_CRS%40DF_CRS&df[ag]=OECD.DCD.FSD&df[vs]=1.6&isAvailabilityDisabled=false&page=0",
    "source_data_url": "https://webfs-dcd.oecd.org/files/dotStat/DSD_CRS/CRS.parquet",
    "citation": "OECD (2026), Creditor Reporting System (CRS), OECD Data Explorer, https://webfs-dcd.oecd.org/files/dotStat/DSD_CRS/CRS.parquet (accessed on 2026-09-11)"
  },
  "license": {
    "type": "OECD Terms and Conditions",
    "url": "https://www.oecd.org/en/about/terms-conditions.html",
    "update_cadence": "Quarterly",
    "last_update": "2026-09-11",
    "next_expected_update": null
  },
  "scope_and_units": {
    "countries": [],
    "years_covered": "1973-2024",
    "granularity": null,
    "currencies": []
  },
  "methodology": {
    "description": null
  },
  "data_notes": [],
  "usage": {
    "api_access": null,
    "python": null
  },
  "transformation_log": [
    {
      "transformation": "Download the source data",
      "description": "The complete CRS file is downloaded from the OECD each time the pipeline runs, and replaces the previous copy, so the data reflects the OECD's latest release."
    },
    {
      "transformation": "Exclude donor core contributions to multilaterals",
      "description": "The OECD instructs that donor core contributions to multilateral organisations, reported as ordinary CRS rows flagged `bi_multi = 2`, are excluded to compute bilateral flows. These contributions are already reported in Members' Total Use of the Multilateral System, so keeping them would double count."
    },
    {
      "transformation": "Standardise providers and recipients",
      "description": "Provider and recipient codes are standardised to Data Commons IDs used across the platform, so data can be compared across datasets."
    },
    {
      "transformation": "Select dimensions",
      "description": "Every figure is reported against the year, the provider and the recipient, and four dimensions from the CRS: type of flow, co-operation modality, type of finance and purpose code. The CRS describes each activity in far more detail than this, including project titles, descriptions, channels and policy markers, none of which is carried through."
    },
    {
      "transformation": "Aggregate totals",
      "description": "Activities sharing the same year, provider, recipient and dimensions are summed. Commitments, disbursements, net disbursements and grant equivalents are each aggregated as separate measures. Every figure is reported in US dollars at current prices."
    }
  ],
  "version_history": [],
  "gaps": [
    "details.description",
    "license.next_expected_update",
    "scope_and_units.countries",
    "scope_and_units.granularity",
    "scope_and_units.currencies",
    "methodology.description",
    "data_notes",
    "usage.api_access",
    "usage.python",
    "version_history"
  ],
  "document_errors": [
    {
      "member": "version_history",
      "line": 1,
      "reason": "missing_release_title"
    }
  ],
  "licence": {
    "type": "OECD Terms and Conditions",
    "url": "https://www.oecd.org/en/about/terms-conditions.html",
    "update_cadence": "Quarterly",
    "last_update": "2026-09-11",
    "next_expected_update": null
  }
}
```

Read from the dev graph (`provenance/OECDCreditorReportingSystem`, an orphan Provenance). Its changelog headings include a date and no title, so `version_history` is empty and `document_errors` names the first heading. `next_expected_update` is `null` until the pipeline writes `nextDataRefreshDate`.

---

### `GET /api/graph/sources`

The source index: every source this deployment admits data from, the Data Commons that serves it, the datasets and provenances admitted under it, and the ones it excludes. A caller can link each provenance at `GET /api/graph/documentation/{dcid}`. The route does not make any graph read and has no refusal code associated with the route. The body is encoded once per origin catalogue `build_id` and answers `public, max-age=300` with a strong `ETag` and a gzip representation.

The index joins two things. The origin registry (`origin_catalogue/data/registry.toml`, packaged with the service) lists the reviewed base Data Commons sources and UN System Data Commons agencies, with each base source's excluded provenances and each UN agency's excluded observation groups. The request's origin catalogue lists the provenances admitted under each source. Entries come in this order:

1. one entry per DFO source, in provenance-table order, grouping each DFO provenance under the `Source` its `source` arc names, with no exclusions;
2. each base registry entry, in registry order;
3. each UN agency, in registry order, left out when the UN origin is off (`ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED`). On the UN deployment every agency sits under one `Source`, so the agency provenance stands as the source and as its one provenance.

Each entry lists `datasets`, each `{ ref, label, provenances: [{ ref, label }] }`, in first-seen order. A provenance groups under its first `isPartOf` parent typed `Dataset`; a provenance with no Dataset forms its group, keyed and labelled by itself, so `datasets[].ref` is then the provenance dcid. A registry entry the loaded catalogue does not list any provenance under serves `datasets: []`, as when the registry is newer than the catalogue build. `provenances[].label` is the provenance table's name.

Each dataset also includes five card facts, the same values `GET /api/graph/documentation/{ref}` serves for it: `description` (`details.description`), `licence_type` (`licence.type`), `update_cadence` (`licence.update_cadence`), `years_covered` (`scope_and_units.years_covered`) and `source_url` (`details.source_url`). The catalogue job computes them at build time from the graph (`dfo_data_tools.indexes.origin_catalogue.serving.card_facts`) and stores the licence's label and the raw `sourceReleaseFrequency` token, which this route maps to its label as the documentation route does. They follow that route's roll-up rules over the Dataset's admitted children, and an orphan provenance is its sole child. Each is `null` where the documentation page serves `null`. A UN agency is its entry, with the facts the UN deployment states for its Provenance. `license_type` has the same value as `licence_type`, and the schema marks it deprecated. A card and its page agree for the graph the loaded build read. The build refreshes them at each identity change, at least weekly, so a card can lag a graph edit the page already shows. An empty `exclusions` list states that the entry was reviewed for overlap with DFO.

A base source's `exclusions` lists the provenances it has that the deployment does not admit, each `{ ref, reason }`. `reason` is `superseded_by_dfo` for an upstream copy of a dataset DFO imports, and `superseded_by_un_system` for a provenance whose data the UN System Data Commons serves (`dc/base/UN_SDG`). The index names no successor: each answer names its provenance and Data Commons. DFO sources and UN agencies do not list any exclusions, including an observation group a UN agency's registry entry excludes.

A provenance a base source excludes is never also listed under that source's `datasets`, even when the loaded build, older than the registry, still has it.

```json
{
  "sources": [
    {
      "source": {
        "ref": "dc/s/OrganisationForEconomicCo-operationAndDevelopmentOecd",
        "label": "Organisation for Economic Co-operation and Development (OECD)"
      },
      "data_commons": {
        "id": "dfo",
        "label": "Development Finance Observatory"
      },
      "datasets": [
        {
          "ref": "provenance/OECDCreditorReportingSystem",
          "label": "OECD Creditor Reporting System",
          "provenances": [
            {
              "ref": "provenance/OECDCreditorReportingSystem",
              "label": "OECD Creditor Reporting System"
            }
          ],
          "description": "The Creditor Reporting System (CRS) is the OECD Development Assistance Committee's activity-level database of development finance. ...",
          "license_type": "OECD Terms and Conditions",
          "update_cadence": "Quarterly",
          "years_covered": "1973-2024",
          "source_url": "https://data-explorer.oecd.org/vis?tm=crs&pg=0&snb=30&df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_CRS%40DF_CRS&df[ag]=OECD.DCD.FSD&df[vs]=1.6&isAvailabilityDisabled=false&page=0",
          "licence_type": "OECD Terms and Conditions"
        }
      ],
      "exclusions": []
    },
    {
      "source": { "ref": "dc/s/WorldBank", "label": "World Bank" },
      "data_commons": { "id": "base", "label": "Data Commons by Google" },
      "datasets": [
        {
          "ref": "dc/d/WorldBank_WorldDevelopmentIndicators",
          "label": "World Development Indicators",
          "provenances": [
            {
              "ref": "dc/base/WorldDevelopmentIndicators",
              "label": "World Development Indicators"
            }
          ],
          "description": "The primary World Bank collection of development indicators encompassing global economic and social data.",
          "license_type": "Creative Commons Attribution License",
          "update_cadence": "Monthly",
          "years_covered": null,
          "source_url": "https://datacatalog.worldbank.org/search/dataset/003771",
          "licence_type": "Creative Commons Attribution License"
        }
      ],
      "exclusions": [
        { "ref": "dc/base/WorldBank_IDS", "reason": "superseded_by_dfo" }
      ]
    },
    {
      "source": {
        "ref": "dc/s/UnitedNationsUn",
        "label": "United Nations (UN)"
      },
      "data_commons": { "id": "base", "label": "Data Commons by Google" },
      "datasets": [],
      "exclusions": [
        { "ref": "dc/base/UN_SDG", "reason": "superseded_by_un_system" }
      ]
    },
    {
      "source": { "ref": "undata/p/SDG", "label": "SDG Global Database" },
      "data_commons": { "id": "un_system", "label": "UN System Data Commons" },
      "datasets": [
        {
          "ref": "undata/p/SDG",
          "label": "SDG Global Database",
          "provenances": [
            { "ref": "undata/p/SDG", "label": "SDG Global Database" }
          ],
          "description": null,
          "license_type": null,
          "update_cadence": null,
          "years_covered": null,
          "source_url": null,
          "licence_type": null
        }
      ],
      "exclusions": []
    }
  ]
}
```

The example is abridged. It shows four entries, cuts each `datasets` list to at most one and shortens the CRS description, while a served list identifies every admitted dataset under its source. Adding or removing a source is a pull request to the registry file, and `GET /api/graph/capabilities` serves `source_catalogue_curated: true`.

---

### `GET /api/graph/schema`

The deployment's Data Commons schema as one document: every Class and Property DFO declares, with the nodes they point at, the nodes the code index's `StatVar` rows name, the instances and descendant classes of DFO's value lists, the descendant classes of each base class a DFO-declared property's `rangeIncludes` names when it has at most 500, and the ancestors of all of these. The build lists the `<-subClassOf` subjects of each such base range class and of each subclass found, each class listed once, and its descendants join the document only when every listing in its tree read every subject and the tree has at most 500 classes below it. A base range past that, such as `Thing`, stops listing once the classes found pass 500 and adds none of them. On the dev graph the document has 1,482 nodes, and the base ranges `Class`, `Country`, `Number`, `Organization`, `Provenance` and `Text` have their whole tree in it; `Thing`, whose first listing finds 868 subclasses, does not. The body is `{generation, nodes}`. `generation` is the graph generation token the document was built from, `null` when the token is unknown, and `nodes` has one entry per member, sorted by `ref`.

A node includes `ref`, `label`, `description`, `types`, `alternate_name`, `sub_class_of`, `sub_property_of`, `specialization_of`, `domain_includes`, `range_includes`, `classification_code`, `other_properties`, `provenances`, `declared_by` and `instances`. `ref` is the node's dcid and `label` its name, as on the node route's envelope. The list members are the values of the Data Commons property of the same name in snake case (`types` is `typeOf`), each sorted. A dcid the graph does not have is not a node, and the arc that names it keeps the dcid.

- `label` follows `dfo_data_tools.datacommons.graph.wire.arcs.display_name`: the name `dfo_data_tools.platform.vocabulary.place_names` reviews for a place, else the greatest `name` value by code point, with a name equal to the dcid counting as none. It is `null` when the graph does not give any name.
- `description` is the smallest `description` value by code point, or `null`.
- `provenances` lists the Provenances that declare the node's `typeOf` arcs, verbatim, read with the node's values in one live read of the node. `declared_by` names the origin that declares the node, with the origin ids the Graph surface uses elsewhere: `"dfo"` when any of its Provenances is DFO's, `"base"` when every one is base Data Commons', and `"un_system"` otherwise. A Provenance's origin is the one the origin catalogue's provenance table names for it, and for a Provenance the table does not list, its prefix decides: `dc/base/` is base, `undata/` the UN origin, and any other DFO. The table lists the data Provenances the catalogue admits and none of the ontology's, so `provenance/DFOOntology` takes the prefix rule. The Provenances are those the node's `typeOf` targets include, so a target with none adds nothing. `declared_by` is `null` when the node has no `typeOf` arc or none of its `typeOf` targets includes a Provenance, and its `provenances` is then empty. The build logs one warning that counts the nodes with a `typeOf` target that has no Provenance and the terms below whose listing entries include none, naming the first ten of each. The check treats a property with a `null` `declared_by` as one DFO does not declare.
- `other_properties` has every other outgoing property the graph returns for the node, keyed by property dcid: `{"wbCode": [{"value": "DOD"}], "nationalCurrencyOf": [{"ref": "country/KEN"}]}`. Each value has exactly one member: `{"ref": <string>}` when it names a node and `{"value": <string>}` when it is a literal. A literal is the string returned by the graph, never parsed to a number or boolean, so `iso4217NumericCode` reads `{"value": "404"}`. A value the graph returns once per declaring Provenance appears once. Properties are sorted by dcid and values by their text, a node reference before a literal of the same text. A literal longer than 2,000 characters, such as a geometry, is left out, a property keeps its first 100 values in that order, and the build logs one warning counting the values left out and naming the first ten node and property pairs. A node with no other property has `{}`. The named members are a closed set: they never appear in `other_properties`, and a property promoted to a named member later leaves the map. The set of other properties is open. On the dev graph 497 of 1,482 nodes include one or more, among them `iso4217AlphaCode`, `iso4217NumericCode` and `currencyStatus` on each of the 270 currencies, `dacCode`, `nationalCurrencyOf`, `m49Code`, `wbCode`, `isProvisional`, and the `StatVar` properties of the few `StatVar` nodes the document has. The 15 `text` literals of the published agent skills pass 2,000 characters and are left out; the longest literal kept has 1,935 characters, and the most values on one property is 27.
- `instances` is `{refs, complete}` on a Class that is a value list: `refs` are the nodes typed by the class or by any of its subclasses, sorted. A DFO-declared Class is a value list when its `subClassOf` chain reaches `Enumeration` or the `rangeIncludes` of a DFO-declared property names it, and so is every DFO-declared subclass of such a class. The build lists the `<-subClassOf` subjects of each DFO value list, then of each subclass found as soon as its parent's listing lands, until no new class appears, in requests of up to 12 classes and up to 1,000 subjects a class, and every subclass found joins the document, as the descendants of a base range class do. Its list has what the `<-typeOf` listing of the class and of each DFO-declared subclass read, up to 5,000 subjects a listing, plus the nodes `StatVar` rows use typed by a base subclass, and these instances join the document. A base Class is a value list only when its chain reaches `Enumeration`, and it lists only the nodes `StatVar` rows use, typed by it or any subclass. `Enumeration` itself and base classes that are no enumeration, such as `Thing`, `Country` or `Provenance`, are no value list, though the descendants of a base range class join the document. `complete` is `true` only when every class the list covers is DFO-declared, its listing read every subject, and every subclass listing below the list read every subject, so `refs` is every instance the graph has. Where it is `false`, `refs` has some of them. `instances` is `null` on every other node, and on a Class whose list has no node and is not complete. On the dev graph 54 Classes include it, 53 of them DFO-declared and complete: `CurrencyDenomination` lists 272 instances, the 270 of its subclass `CurrencyUnit` and the 2 of `NonSpecificCurrency`, `Grouping` 122, its 5 and those of its subclasses, `DACUnspecifiedParty` 8 and `IDSUnidentifiedCreditor` 3. The one base list is `EconomicMetricEnum`, with the 1 instance `StatVar` rows use.

One build yields this body and the terms body. It runs as a single job on the DCP-read executor, with one worker, and its result is kept in a single-flight cache of two entries keyed by the graph generation token, the content hash of the code index and the origin catalogue's build. A request stamped with an unknown generation therefore keeps the entry of the known one. A generation change clears the cache. Concurrent requests share one build. A request first waits up to 3 s for a stale generation read (`SCHEMA_GENERATION_WAIT_SECONDS`), so an instance back from an idle spell keeps its entry, then up to `GRAPH_NODE_TIMEOUT_SECONDS` for the build. The build itself may run for 60 s (`dfo_apis.graph.config.SCHEMA_FLIGHT_TIMEOUT_SECONDS`). A deployed instance starts building the document in its lifespan, serves while it builds, and waits for it in the background for up to 60 s (`dfo_apis.graph.config.SCHEMA_FLIGHT_TIMEOUT_SECONDS`); a build that runs past that logs a warning, and the first request joins it or builds again. A build that fails logs a warning and the first request builds again, except a truncated listing or a document with no DFO node under a known generation: the entry keeps that refusal for 60 s (`SCHEMA_REFUSAL_TTL_SECONDS`), and a request within that time answers it `500` with no build.

Each body is encoded once with its keys in the models' field order and every list sorted, so two builds of one graph give the same bytes. The route answers `public, max-age=300` with a strong `ETag` and a gzip representation, and honours `If-None-Match` with `304`.

Failures:

- `503 service_unavailable`, retryable with `Retry-After: 5` and `cause: {"code": "schema_building"}`: the request's wait passed while the build runs on. The build stores its result for the next request.
- `504 timeout`: the build outlived its 60 s deadline and stored nothing, or a graph read passed its deadline.
- `500 internal_error`, not retryable: a Class or Property listing reached its cap, or the document has no node whose `declared_by` is `"dfo"`. A graph that stopped naming provenances would serve every node `declared_by: null`, and the check would judge no range or domain, so the build refuses instead. A retry within the 60 s the refusal is kept answers the same `500`.
- `502 upstream_error`: a DCP read answered 4xx other than 429.
- `503 service_unavailable`, retryable, with `cause: {"code": "upstream_rate_limited"}`: a DCP read answered 429. `Retry-After` includes the seconds the graph's `Retry-After` named, 5 where it named none.
- `503 service_unavailable`, retryable: any other read failure, or every DCP-read worker busy.

Under a known generation the cache keeps these two refusals for 60 s (`SCHEMA_REFUSAL_TTL_SECONDS`) and answers every request in that time with the same `500` and no build; the first request after it builds again, so one empty or truncated upstream listing refuses requests for a minute. Under an unknown generation the cache keeps nothing, and the next request builds again. Any other failed build is not kept. The example keeps two nodes. A served document has every node.

```json
{
  "generation": "graph_<token>",
  "nodes": [
    {
      "ref": "CRSPurposeCode12220",
      "label": "basic health care (CRS Purpose)",
      "description": "Basic and primary health care programmes; paramedical and nursing care programmes; supply of drugs, medicines, and vaccines related to basic health care; and activities aimed at achieving universal health coverage.",
      "types": ["CRSPurposeCodeEnum"],
      "alternate_name": [
        "PHC",
        "UHC",
        "nursing care",
        "paramedical care",
        "primary health care",
        "universal health coverage"
      ],
      "sub_class_of": [],
      "sub_property_of": [],
      "specialization_of": ["CRSPurposeCode122"],
      "domain_includes": [],
      "range_includes": [],
      "classification_code": ["12220"],
      "other_properties": {},
      "provenances": ["provenance/DFOOntology"],
      "declared_by": "dfo",
      "instances": null
    },
    {
      "ref": "crsPurpose",
      "label": "CRS purpose",
      "description": "The activity's purpose stated as a CRS purpose code. Narrows financing purpose.",
      "types": ["Property"],
      "alternate_name": [],
      "sub_class_of": [],
      "sub_property_of": ["financingPurpose"],
      "specialization_of": [],
      "domain_includes": ["FinancingEvent"],
      "range_includes": ["CRSPurposeCodeEnum"],
      "classification_code": [],
      "other_properties": {},
      "provenances": ["provenance/DFOOntology"],
      "declared_by": "dfo",
      "instances": null
    }
  ]
}
```

---

### `GET /api/graph/schema/terms`

Every Class and Property the DFO graph lists by `typeOf`, base Data Commons terms included, as `{generation, terms}`. The listing reads the mixer alone, so the UN origin's terms are absent even on a deployment that serves the UN origin. `GET /api/graph/schema/terms/un_system` lists them. Each term is `{ref, label, types, provenances, declared_by}`, sorted by `ref`. `types` is `["Class"]`, `["Property"]` or both. `label`, `provenances` and `declared_by` follow the rules of the schema document. A term whose listing entries have no Provenance has empty `provenances` and a `null` `declared_by`.

The route reads the same cached build as `GET /api/graph/schema`, so its caching (`public, max-age=300`, a strong `ETag`, gzip, `304`) and its failures are the same as that route's, and a request that follows one for the document does not make any graph read.

```json
{
  "generation": "graph_<token>",
  "terms": [
    {
      "ref": "amount",
      "label": null,
      "types": ["Property"],
      "provenances": ["dc/base/Schema"],
      "declared_by": "base"
    },
    {
      "ref": "crsPurpose",
      "label": "CRS purpose",
      "types": ["Property"],
      "provenances": ["provenance/DFOOntology"],
      "declared_by": "dfo"
    }
  ]
}
```

---

### `GET /api/graph/schema/terms/un_system`

Every Class and Property the UN System Data Commons declares, as `{generation, terms}` in the shape of `GET /api/graph/schema/terms`, with `generation` always `null`, since the UN deployment serves no generation token. The route reads `Class <-typeOf` and then `Property <-typeOf` from the UN deployment's client, one listing at a time, and keeps each term whose listing Provenances include one outside base Data Commons. Every Provenance the UN deployment serves outside `dc/base/` is a UN declaration, so a term with base and UN Provenances both counts as `un_system`, and so does one whose Provenance the schema document's rule would call `dfo`. That keeps `unCode` and `unConcept`, which the UN deployment declares under `undata/p/UNData` with no `undata` prefix, and the base-named Classes it declares again, such as `Dataset` and `Topic`. It leaves out the base Data Commons terms the UN deployment also lists, which the default terms route serves, and logs the terms whose entries have no Provenance, which it leaves out too. The UN deployment lists 2,105 Classes and 6,129 Properties and declares 219 and 215 of them. The default terms route lists every one of the other 1,886 Classes and 5,914 Properties, so no term is missing from both routes.

Each listing is read page by page, and a failed page is requested again independently, keeping the pages already read. A page the UN front door answers with `429` is requested again after 5 s and then 15 s, one budget for both listings, or after the response's `Retry-After` where that is longer, so a build with no `Retry-After` spends at most 20 s waiting on `429`s inside its 60 s deadline. A page that repeats a token the listing was already given is requested again after 1, 2 and 4 s. A wait that would leave less than 5 s before the deadline for the page's read is not taken, and the page's error answers as below. A listing whose pages do not add any subject and no new Provenance of a subject for 3 pages stops as stalled. Each wait logs one line.

The lifespan starts the body beside the schema document, serves while both build, and waits for them in the background for at most 60 s. The body is cached per UN cache generation (the bound origin catalogue's build and the UTC date), so a change on the UN deployment shows from the next UTC day or catalogue build. Once the route has served a body, a request that does not find any entry for the current generation starts or joins its build and answers the body it served last at once, as it does while the build fails or its refusal is kept, so the UTC rollover and a catalogue build answer no `503`. Before any body is served, concurrent first requests share one build. A request whose wait passes 10 s answers `503 service_unavailable`, retryable, with `Retry-After: 5` and `cause: {"code": "schema_building"}`, and the build lands for the next request. A build past its 60 s deadline answers `504 timeout`, and a failed read answers as it does on `GET /api/graph/schema`. Three refusals are kept, so the requests of their window answer them with no build: a listing at its cap, a non-retryable `500 internal_error`, kept for 60 s; a listing that names no UN term, as the UN deployment does mid-reload, a retryable `503 service_unavailable` with `cause: {"code": "listing_incomplete"}`, kept for 60 s; and a listing still answering `429`, a retryable `503 service_unavailable` with `cause: {"code": "upstream_rate_limited"}`, kept for 60 s or the front door's `Retry-After` where that is longer. Each `503` sends `Retry-After` with the seconds left on the refusal. Any other failed build is not kept. At shutdown a build stops at once, during a wait or before its next request. The body answers `public, max-age=300` with a strong `ETag`, a gzip representation and `304` on `If-None-Match`, so a browser or CDN can serve it for up to 5 minutes after the UN origin is switched off.

A deployment that does not serve the UN origin (`ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED` off) answers `404 not_found`, not retryable, with `cause: {"code": "origin_not_served"}` and `Cache-Control: no-store`, and sends the UN deployment nothing.

```json
{
  "generation": null,
  "terms": [
    {
      "ref": "unCode",
      "label": "UN Data source code",
      "types": ["Property"],
      "provenances": ["undata/p/UNData"],
      "declared_by": "un_system"
    },
    {
      "ref": "undata/AGE",
      "label": "Age",
      "types": ["Class"],
      "provenances": ["undata/p/UNData"],
      "declared_by": "un_system"
    }
  ]
}
```

---

### `GET /api/graph/schema/usage`

How each Provenance of the code index uses the model. The body is `{provenances}`, sorted by `ref`, with one entry for each dataset that at least one `StatVar` row of the index names. The entry is a plain table's Provenance, or a declared dataset's id for the provenances that are part of its graph `Dataset`, whose member provenances appear in no entry. The route joins the code index with the served coverage index and one batched read of every Provenance node's `name` and `description`, each empty answer confirmed alone.

An entry has:

- `ref`, `label` and `description`: the Provenance's dcid, its node's display name (the greatest of its `name` values, a name equal to the dcid left out) and the least of its `description` values, each `null` when the graph has no corresponding value or node.
- `stat_var_count`: how many statistical variables the Provenance publishes. A `StatVar` that two Provenances publish counts under both.
- `patterns`: the distinct combinations of `population_type`, `measured_property`, `stat_type`, `measurement_qualifier`, `measurement_denominator`, `constraint_properties` and `observation_properties` over its statistical variables, each with its `stat_var_count` and the first three of its statistical variables' dcids as `examples`. They are sorted by `stat_var_count` descending, then by the fields.
- `constraint_values`: for each constraint property the statistical variables set, sorted by `property`, the `values` it takes, each `{value, stat_var_count}`, sorted by value.
- `facets`: `units`, `scaling_factors`, `measurement_methods`, `observation_periods` (ISO 8601 durations such as `P1Y`) and `currencies` (ISO 4217 codes) read from the coverage `series` of the Provenance, or of every member provenance of a declared dataset, each list sorted and distinct, and empty where coverage has nothing.

The body is built once per code index and coverage build, by one build that concurrent first requests share, and kept until the generation changes or the generation stamp's maximum age passes. A request that finds another coverage build rebuilds it. A request whose wait passes 10 s while the build runs answers `503 service_unavailable`, retryable, with `Retry-After: 5` and `cause: {"code": "schema_building"}`. A build past its 60 s deadline answers `504 timeout`, and a failed node read answers as it does on `GET /api/graph/schema`. A failed build is not kept. It answers `public, max-age=300` with a strong `ETag`, a gzip representation and `304` on `If-None-Match`. The example is abridged. It keeps the first pattern and the first two values of the first constraint property, and `...` marks each cut list.

```json
{
  "provenances": [
    {
      "ref": "provenance/OECDDAC2B",
      "label": "OECD DAC2b",
      "description": "Other official flows and officially supported export credits that providers report to the OECD, by recipient and type of flow.",
      "stat_var_count": 14,
      "patterns": [
        {
          "population_type": "FinancialFlow",
          "measured_property": "amount",
          "stat_type": "measuredValue",
          "measurement_qualifier": "Nominal",
          "measurement_denominator": null,
          "constraint_properties": [
            "dac2bAidType",
            "dacTypeOfFinance",
            "financialFlowType",
            "nettingBasis"
          ],
          "observation_properties": [
            "financingProvider",
            "financingRecipient"
          ],
          "stat_var_count": 10,
          "examples": [
            "Amount_FinancialFlow_Gross_Disbursement_DACTypeOfFinanceGrants_DAC2bAidType201_Nominal",
            "Amount_FinancialFlow_Gross_Disbursement_DACTypeOfFinanceNonGrants_DAC2bAidType204_Nominal",
            "Amount_FinancialFlow_Gross_Disbursement_DACTypeOfFinanceNonGrants_DAC2bAidType292_Nominal"
          ]
        },
        ...
      ],
      "constraint_values": [
        {
          "property": "dac2bAidType",
          "values": [
            {
              "value": "DAC2bAidType201",
              "stat_var_count": 1
            },
            {
              "value": "DAC2bAidType204",
              "stat_var_count": 1
            },
            ...
          ]
        },
        ...
      ],
      "facets": {
        "units": [
          "CurrencyUSD"
        ],
        "scaling_factors": [],
        "measurement_methods": [],
        "observation_periods": [
          "P1Y"
        ],
        "currencies": [
          "USD"
        ]
      }
    },
    ...
  ]
}
```

---

### `GET /api/graph/schema/usage/base` and `/api/graph/schema/usage/un_system`

How each base Data Commons Provenance, or each UN System agency's Provenance, uses the model, in the shape of `GET /api/graph/schema/usage` and with its grouping and ordering, plus `terms`. The body comes from the resident origin catalogue and the bound graph release (`dfo_apis.graph.schema.origin_usage.build_origin_usage`), with no graph read, and admits what the catalogue admits, whatever the request's source scope:

- `base` counts each variable of the catalogue's base variable table under each of its Provenances the catalogue admits. A Provenance the registry excludes, a variable withheld under one, and a variable a UN agency supersedes have no entry.
- `un_system` counts each variable of the UN tables under its agency's Provenance. An observation group the registry excludes has no variable there, and an agency row with no admitted variable has no entry.

A base variable's arcs are the ones `GET /api/graph/node/{dcid}` reads (`Catalogue.held_arcs`): the bound release's for a variable the release includes as DFO, else the catalogue's arc tables', whose build-time DFO rows give way to the release. A variable whose node is DFO's and which the release omits has no row. A variable's shape fields come from its arcs as the catalogue's family tables read them (`dfo_data_tools.indexes.origin_catalogue.tables.families.VariableArcs`). A property reads as its first literal, else its first node, and a `measurementQualifier` whose every target is a `ProvisionalNode` reads as `null`. A `measurementDenominator` with targets but no value, or whose every target is a `ProvisionalNode`, is unresolved. The pattern keeps the target it names (`null` for none) and sets `measurement_denominator_unresolved` to `true`, so it stays apart from a pattern with no denominator. Every pattern of these two routes includes `measurement_denominator_unresolved`, and `GET /api/graph/schema/usage` leaves it out. A declared constraint whose value the arcs leave out counts in its pattern's `constraint_properties` and adds nothing to `constraint_values`. `label` is the catalogue's name for the Provenance and `description` its source-index entry's description, including a UN agency. `facets` is an empty list, since the coverage index covers DFO observation groups alone.

`terms` lists, sorted by `ref`, every node the patterns and constraint values name, each `{ref, label, types}` with the label `GET /api/graph/node/{dcid}` gives the node and the sorted types the variables' arcs to it include. The label is the display name of the node's names where the catalogue has the node, the arc tables' label where one of their arcs names it, and otherwise the display name of the names the variables' arcs include, as for a UN `series`. A name equal to the dcid is no label, so `Person` reads `null`. It labels the UN `series` and the base terms that `GET /api/graph/schema/terms` does not list. `GET /api/graph/schema/usage` has no `terms`.

On the dev catalogue the base body has 91 Provenances, 86,893 `StatVar`-Provenance pairs, 5,861 patterns (15 with an unresolved denominator) and 9,466 terms, 3.9 MB raw and 261 KB gzip. The UN body has 14 agencies, 93,270 statistical variables, 3,466 patterns and 5,771 terms, 2.6 MB raw and 220 KB gzip. Each build and encode takes about 1 s and logs one line with its time and size.

Each body is built once per origin catalogue build and graph release, by one build that concurrent first requests share. The two origins share one cache of two entries, evicted least recently used, so a request bound to another build or release builds its body and evicts the oldest entry, and an entry also ends when the cache's maximum age passes. A request whose wait passes 10 s answers `503 service_unavailable`, retryable, with `Retry-After: 5` and `cause: {"code": "schema_building"}`, and a build past its 60 s deadline answers `504 timeout`. Each answers `public, max-age=300` with a strong `ETag`, a gzip representation and `304` on `If-None-Match`.

A deployment that does not serve the UN origin (`ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED` off) answers `GET /api/graph/schema/usage/un_system` with `404 not_found`, not retryable, with `cause: {"code": "origin_not_served"}` and `Cache-Control: no-store`, and builds nothing. The base route answers whatever the setting. A bound catalogue that is not a loaded snapshot has no tables, and both routes answer it with the same `404`.

The example is abridged. It keeps the first pattern, the first two values of the first constraint property and two terms, and `...` marks each cut list.

```json
{
  "provenances": [
    {
      "ref": "dc/base/Adolescent_Birth_Rate",
      "label": "Adolescent Birth Rate",
      "description": "The annual number of births to females aged 10-14 or 15-19 years per 1,000 females in the respective age group.",
      "stat_var_count": 2,
      "patterns": [
        {
          "population_type": "Person",
          "measured_property": "fertilityRate",
          "stat_type": "measuredValue",
          "measurement_qualifier": null,
          "measurement_denominator": "Count_Person_10To14Years_Female",
          "measurement_denominator_unresolved": false,
          "constraint_properties": [
            "age",
            "gender"
          ],
          "observation_properties": [],
          "stat_var_count": 1,
          "examples": [
            "FertilityRate_Person_10To14Years_Female_AsAFractionOf_Count_Person_10To14Years_Female"
          ]
        },
        ...
      ],
      "constraint_values": [
        {
          "property": "age",
          "values": [
            {
              "value": "Years10To14",
              "stat_var_count": 1
            },
            {
              "value": "Years15To19",
              "stat_var_count": 1
            }
          ]
        },
        ...
      ],
      "facets": {
        "units": [],
        "scaling_factors": [],
        "measurement_methods": [],
        "observation_periods": [],
        "currencies": []
      }
    },
    ...
  ],
  "terms": [
    ...
    {
      "ref": "Count_Person_10To14Years_Female",
      "label": "Count of females aged 10 to 14 years",
      "types": [
        "StatisticalVariable"
      ]
    },
    ...
    {
      "ref": "Years10To14",
      "label": "Years 10 To 14",
      "types": [
        "QuantityRange"
      ]
    },
    ...
  ]
}
```

---

### `GET /api/graph/schema/node/{dcid}`

One node the graph has and its schema neighbours, as `{generation, centre, nodes, capped}`. It serves any node, base, UN or DFO, whether or not the schema document has it, so a UN `series` or a base property such as `age` opens here. `{generation, nodes}` has the shape of the schema document, so a reader that reads that document reads this body too. `dfo_apis.graph.schema.node_view.build_node_view` builds it.

- `centre` is the node as a full schema document node, with every outgoing arc the graph has and `declared_by` by the schema document's rule.
- `nodes` has one entry per neighbour, sorted by `ref`: each node target of the centre's arcs (those of `typeOf`, `subClassOf`, `subPropertyOf`, `specializationOf`, `rangeIncludes` and `domainIncludes`, and those `other_properties` keeps, such as a UN `series`' `unConcept`), each subject that points at the centre through one of those five schema arcs, and for a Class every class below it, up to 1,000 over 12 levels. A neighbour includes its `label` and `types` and only the arcs the graph answered that tie it to the centre, to the centre's `subClassOf` chain or to the classes below the centre, so a walk down `sub_class_of` from a Class centre reaches each class the view lists below it. Its `provenances` are those of the arcs read from it (a member's `typeOf`, an in-arc subject's arc, a class's `subClassOf` edge below the centre, a chain class's `subClassOf` edges), and `declared_by` follows from them. A neighbour the view read no arc from, such as a target of the centre's arcs, has empty `provenances` and a `null` `declared_by`, since the centre's arc to it names the centre's declarer. Its other members are empty and its `description` `null`.
- `capped` lists each listing the view cut as `{ref, property}`, the node listed and the property, sorted: an in-arc listing that stopped at 1,000 subjects or whose walk passed 2 MiB (the centre's `typeOf` for a value list's members, any of the centre's five schema arcs, and a value's type class under `rangeIncludes`), a property of the centre whose values are all literals and total more than 32 KiB, which the centre leaves out, a property of the centre's `other_properties` past 100 values or with a literal past 2,000 characters, `subClassOf+` on a Class centre whose walk below stopped at 1,000 classes or 12 levels with a class below it unread, `rangeIncludes/subClassOf+` on a Property centre with more than three range classes, and `typeOf/rangeIncludes` on a value centre with more than three type classes.
- `generation` is the mixer's generation token for a node read from the mixer, `null` when it is unknown, and always `null` for one read from the UN deployment.

A Class whose `subClassOf+` closure has `Enumeration` is a value list: the view lists up to 1,000 of its `<-typeOf` members as neighbours and sets the centre's `instances`, `complete` only when the listing read every member and the class has no narrower class. When `Enumeration` is not a direct parent, the view reads the direct `subClassOf` edges of the closure, each empty answer read again alone, so every edge of the chain is one the graph answered. Each class below the centre and each chain parent that reaches `Enumeration` gets `instances: {refs: [], complete: false}`. A Property reads the closure of each of its first three range classes other than `Thing`, and a range class that descends from `Enumeration` gets `instances: {refs: [], complete: false}`, so the range class of a property such as `undataSeries` reads as a value list where the schema document lacks it. A value, a node typed neither Class nor Property, reads the `<-rangeIncludes` subjects of its first three type classes other than `Thing`, sorted, and their closures, and a type class that descends from `Enumeration` gets `instances: {refs: [<centre>], complete: false}`. A Property with more than three range classes names `{ref: <centre>, property: "rangeIncludes/subClassOf+"}` in `capped`, and a value with more than three type classes `{ref: <centre>, property: "typeOf/rangeIncludes"}`. Only a value list's centre has its `<-typeOf` read, so `Place` does not list any members.

A Class reads the classes below it one level at a time, with one `<-subClassOf` read per level from its narrower classes down, since the UN deployment answers `<-subClassOf+` without its classes (for `Enumeration` there, the closure reaches 869 classes and the direct subclasses number 1,048, 212 of them UN classes the closure leaves out). Each level's read stops at the room left under 1,000 classes summed over the level's classes. A walk that reaches 1,000 classes or 12 levels reads at most one subject below its last level, and names `subClassOf+` in `capped` only when that read finds a class. On the dev mixer the deepest chain below `Thing` has 11 levels and the walk from `Thing` reaches 1,957 classes, so a view of `Thing` stops at 1,000 and names `subClassOf+` in `capped`.

A view takes three reads at once, then at most two more for a value list, three more for a property and five more for a value, and a Class one more per level below its narrower classes, at most 12, all within one flight's deadline. The in-arc read walks its properties in turn. Each response is capped at 2 MiB of decoded JSON and streamed in one attempt. The pages of the centre's `->*`, which the mixer continues for some nodes read alone, share one cap of 8 MiB. An in-arc walk past its cap marks its listing in `capped` and the view builds without it. The centre's `->*`, a closure or a chain edge read past its cap, or a `5xx` answer, fails the read. A read the graph answers with HTTP 429 is sent again after 1 s and then 2 s, one budget for the whole view, while the wait ends before the deadline. A 429 on one in-arc walk sends that walk again. The view leaves out each property of the centre whose values are all literals and total more than 32 KiB, counted as the UTF-8 bytes of each value as a JSON string, and names it in `capped`. The mixer answers `->*` for `country/USA` with 3.7 MB in about 2 s, 3.6 MB of it in eleven geoJson properties of 40 kB to 1.5 MB, which the view leaves out, so its body is 31 kB. For `geoId/06` the view leaves out `geoJsonCoordinates` (189 kB) and `kmlCoordinates` (149 kB). The largest literal property either keeps is the 424 `nameWithLanguage` values of `country/USA`, 14 kB, which the 100-value cut also names in `capped`. The views run on four flight dedicated workers and their reads on twelve, apart from the DCP-read executor, so a view does not take any worker from resolve or node reads. The chain's edge read confirms each empty answer alone on the graph client's process-wide pool of 16 probe workers, which every confirming read of the process shares, so a busy pool delays that read up to the view's deadline. A miss that finds all four flight workers busy answers `503` at once.

Each dcid is read from one deployment:

- A UN id (`undata/...`, or a property such as `undataAge`) is read from the UN deployment's client, once the route has checked that the deployment serves the UN origin.
- Any other id is read from the mixer. A node absent from the mixer, such as `unCode` or `unConcept`, is then read from the UN deployment when the UN origin is served.

Each view is kept in one of two single-flight caches of at most 2,000 entries and 64 MiB of encoded bodies, identity and gzip together: the mixer's keyed by the mixer's generation, the origin catalogue's build and the dcid, which a generation change clears, and the UN deployment's keyed by the UN cache generation (the catalogue's build and the UTC date), the UN origin setting and the dcid. A view with 6,002 neighbours weighs 2.49 MB. A view has no fixed upper weight, since the centre's `other_properties` keep up to 100 node targets for each of any number of properties, so the bound is the 64 MiB budget, which evicts the least recently used views and serves a body past it without keeping it. Beside each view cache, a miss cache of 1,000 dcids keeps that deployment's `node_not_held`, `node_view_too_large` and `graph_not_advancing` refusals, so a made-up dcid evicts no view and is refused again with no read: the mixer's for its generation, the UN deployment's for 300 s. Concurrent requests for one dcid share one read. A request waits 10 s (`GRAPH_NODE_TIMEOUT_SECONDS`) from its start over both deployments. Each flight's deadline is 10 s from its start, so a UN read after a mixer miss gets a separate deadline and can run on after the request's wait has ended. The body answers `public, max-age=300` with a strong `ETag`, a gzip representation and `304` on `If-None-Match`.

Failures:

- `400 request_invalid` at `/dcid`: a dcid longer than 512 characters.
- `404 not_found`, not retryable, with `cause: {"code": "origin_not_served"}`: a UN id on a deployment that does not serve the UN origin (`ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED` off). The UN deployment is sent nothing. A non-UN id the mixer lacks is then `node_not_held`.
- `404 not_found`, not retryable, with `cause: {"code": "node_not_held"}`: no deployment the route reads has the node.
- `500 internal_error`, not retryable, with `cause: {"code": "node_view_too_large"}`: the centre's `->*` answered past 8 MiB, or a closure or chain edge read past 2 MiB. The UN deployment is not read for a node the mixer answers this way.
- `500 internal_error`, not retryable, with `cause: {"code": "graph_not_advancing"}`: a paged read repeated its continuation token or continued after its page cap. The UN deployment is not read for a node the mixer answers this way.
- `504 timeout`: the wait or the reads passed their deadline.
- `502 upstream_error`: a DCP read answered 4xx other than 429.
- `503 service_unavailable`, retryable, with `cause: {"code": "upstream_rate_limited"}`: a DCP read answered 429 after the view's waits. `Retry-After` is set as on `GET /api/graph/schema`.
- `503 service_unavailable`, retryable: any other read failure, or every flight worker busy.

Refusals answer `Cache-Control: no-store`. The route binds no code registry endpoint, so its refusals include platform codes and name the reason in `cause.code`, where `GET /api/graph/node/{dcid}` answers the Graph code `node_not_held` at the top level with the pointer `/dcid`.

The example is the view of `GenderType` in the test graph of `tests/apis/graph/schema/test_node_view.py`, whose labels are the test graph's, abridged to two of its five neighbours, with `...` marking each cut: `Class` and `Enumeration` before `Female`, and `Male` between `Female` and `gender`.

```json
{
  "generation": "graph_<token>",
  "centre": {
    "ref": "GenderType",
    "label": "Gender type",
    "description": null,
    "types": ["Class"],
    "alternate_name": [],
    "sub_class_of": ["Enumeration"],
    "sub_property_of": [],
    "specialization_of": [],
    "domain_includes": [],
    "range_includes": [],
    "classification_code": [],
    "other_properties": {},
    "provenances": ["dc/base/Schema"],
    "declared_by": "base",
    "instances": {"refs": ["Female", "Male"], "complete": true}
  },
  "nodes": [
    ...
    {
      "ref": "Female",
      "label": "Female gender",
      "description": null,
      "types": ["GenderType"],
      "alternate_name": [],
      "sub_class_of": [],
      "sub_property_of": [],
      "specialization_of": [],
      "domain_includes": [],
      "range_includes": [],
      "classification_code": [],
      "other_properties": {},
      "provenances": ["dc/base/Schema"],
      "declared_by": "base",
      "instances": null
    },
    ...
    {
      "ref": "gender",
      "label": "Gender",
      "description": null,
      "types": ["Property"],
      "alternate_name": [],
      "sub_class_of": [],
      "sub_property_of": [],
      "specialization_of": [],
      "domain_includes": [],
      "range_includes": ["GenderType"],
      "classification_code": [],
      "other_properties": {},
      "provenances": ["dc/base/Schema"],
      "declared_by": "base",
      "instances": null
    }
  ],
  "capped": []
}
```

---

### `GET /api/graph/schema/search`

The graph nodes a search box query reaches, as `{query, hits, unavailable}`. `q` is the query, stripped of surrounding whitespace, 1 to 256 characters, and a blank or longer one is refused `400 request_invalid`. `base=1` adds base Data Commons statistical variables and `un=1` the UN System Data Commons. Both default to `0`. `dfo_apis.graph.doors.schema_search` serves it.

The legs run at once, each for at most 6 s from the request's start:

- `dcid`: a query in dcid syntax (the `{dcid}` path parameter's) is read as a whole dcid, from the deployment `GET /api/graph/schema/node/{dcid}` reads it from. The UN deployment is read only with `un=1` and the UN origin served. A deployment has the node by the node view's rule: a read of its `name` and `typeOf` answers, or else a read of every outgoing arc, capped at 8 MiB, finds one. A stored node is the first hit, and one found only by the second read has no label or types.
- `names`: the entity resolver `POST /api/graph/resolve` runs, without near matches, over a query of at most 200 characters. A resolved entity, or each candidate of an ambiguous result, is a hit. The resolver's reads share the DCP-read executor and resolvekit's one worker with the resolve and node routes, so one names leg runs at a time per process and the next waits for it within its 6 s.
- `dfo`, `base`, and `un_system`: one indicator `/v2/resolve` each, `custom_only` on the mixer, with `base=1` `base_only` on the mixer, and with `un=1` `custom_only` on the UN deployment when the UN origin is served. Each keeps its first 10 valid candidates, in the resolver's order, that score at least 0.30 (the search engine's `SEARCH_RECALL_SCORE_FLOOR` default) and are typed `StatisticalVariable` or name no type, and each fails independently. A candidate with a missing score or a malformed member is skipped.

Hits come dcid first, then names, then the three indicator legs' merged by descending score, ties in leg order (`dfo`, `base`, `un_system`) and then the resolver's, each `ref` once, the first kept. Each includes `ref`, `label`, `types`, `declared_by`, `via` (`dcid`, `name`, or `indicator`), and `score`, the resolver's score for an indicator hit and `null` for the others. Two reads of `name` and `typeOf`, one on the mixer and one on the UN deployment where the request reads it, give the name and indicator hits their label, types, and `declared_by`, by the schema document's rule, within 8 s of the request's start. An indicator hit that a read which answered does not find is dropped, as is one the resolver named no type for whose graph types lack `StatisticalVariable`. A failed read names `labels` in `unavailable`, and its hits keep the label the resolver gave (none for an indicator hit), their types so far (none for a name hit, `StatisticalVariable` for an indicator hit the resolver typed so), and a `null` `declared_by`.

A leg that fails or runs out of time is named in `unavailable` (`dcid`, `names`, `dfo`, `base`, or `un_system`), and the others still answer `200`. When every leg run fails, the route answers retryable `503 service_unavailable`. When every failure was a graph read answered `429`, the `503` includes `cause: {"code": "upstream_rate_limited"}` and a `Retry-After` of the longest wait those answers named, 5 s where none named one. The dcid, indicator, and label reads run on 16 dedicated workers, which refuse a read when all are busy. An answer with nothing in `unavailable` is kept in a cache of 512 answers, keyed by the mixer's generation, the bound graph release, whose code index the entity resolver admits by, and, for an answer that read the UN deployment, the UN deployment's generation.

```json
{
  "query": "Kenya",
  "hits": [
    {
      "ref": "country/KEN",
      "label": "Kenya",
      "types": ["Country"],
      "declared_by": "base",
      "via": "name",
      "score": null
    }
  ],
  "unavailable": []
}
```

---

### `POST /api/graph/schema/check`

Checks candidate `StatVar` definitions against the schema. The request is `{rows}`, 1 to 2,000 rows (`caps.max_check_rows`). The route checks rows in order from the first and answers the findings for the rows it checked and how many that is (`rows_checked`). When `rows_checked` is less than the rows sent, send the rows from that index in the next request. Every response checks at least one row.

A `400 request_invalid` means the envelope or a size bound is wrong: the body is not JSON, `rows` is missing, empty or longer than 2,000, a member is unknown, a row names more than 16 constraint properties (`caps.max_check_constraint_properties`) or 4 observation properties (`caps.max_check_observation_properties`), a string is longer than 512 characters, or a constraint value is a number past plus or minus 2**53 (9,007,199,254,740,992), `NaN` or an infinity. The pointer names the first member at fault, with its row: `/rows/37/constraint_properties`. Everything else about a row's content is a finding.

A row has the `StatVar`'s definition fields, since it is a definition in sheet form:

- `dcid`: the `StatVar`'s dcid. When the code index serves it, the row is compared with the served definition.
- `population_type`, `measured_property`, `stat_type`, `measurement_qualifier` and `measurement_denominator`.
- `constraint_properties`: a map of constraint property to value node. A number, a boolean, a string outside dcid syntax or `null` is a fault.
- `observation_properties`: a list of property dcids.

Every member is optional, and an empty string counts as absent. A row with no measured property gets `value_missing`.

With the schema document in hand, the route decides before it submits any work how many rows it checks: it takes rows from the first while the distinct ids they read from the graph stay within an internal budget of 200. The ids counted are the shape fields, constraint properties, observation properties and constraint values the schema document does not have, less the cells no read can decide and the constraint values under a document node that is no `Property`. One row names at most 41 such ids (5 shape fields, 16 constraint properties and their values, 4 observation properties), so the first row always fits. The check then stops before the row whose findings would take the total past 2,000, or the encoded response past 4 MB. One row yields at most 79 findings, which encode to at most 2.20 MB, so the first row always fits. The first request after a graph change builds the schema document, within its 60 s flight deadline, before it decides how many rows to take.

A cell names a node when it is in the node route's dcid syntax. A cell outside that syntax gets `not_a_node` with no read. An id of the UN origin (under `undata/`, or a UN property such as `undataAge`) on a deployment that does not include that origin gets `origin_not_served` with no read, because no read can establish whether the graph has it. The route answers each node a row names from the cached schema document and asks every other named id once for its `typeOf` and `name`. An id the origin catalogue's arc tables have is answered from those tables, a node listed in those tables with no arc as absent, and every other id is read from the graph. The document reads its nodes live. The check answers an id the tables have from those tables.

The check queries every planned id once, in one read: the shape fields, constraint properties, observation properties and constraint values outside the document. It reads no ancestry, so a row's findings depend only on the row, the schema document and the answers to the row's ids, and each row gets the same findings as when sent alone. On the dev graph `currencyOfDenomination=CHF` reads `CHF` alone: its type `Currency` lies outside the document, and the document has the whole descendant tree of DFO's currency range, so `CHF` is outside the range with no further read. For each backend its ids go to (the mixer, and the UN deployment where the deployment serves the UN origin), the read sends its ids outside the arc tables to `/v2/node` in one POST per chunk of 50 ids, then reads each id answered empty alone, 16 at a time. A check reading k ids therefore sends at most k + ceil(k / 50) POSTs with one backend, 204 for 200 ids, and one more with the UN origin served, 205. A front-door refusal splits a POST of several ids into two halves, so a chunk of j ids costs at most 2j - 1 POSTs and a check at most 3k - ceil(k / 50), 596 for 200 ids. On the dev graph a check of 200 absent ids took 2.6 to 4.4 s and one of 41 absent ids 0.7 to 0.9 s. A continuation page adds one POST, and each POST is tried up to 3 times on a 5xx answer or a transport error, all within the route's 30 s deadline. A node read alone with neither a `typeOf` nor a `name` is `node_not_held`, and a node with a name and no `typeOf` is `node_untyped`. A constraint value whose property is not a `Property` listed in the schema does not produce an independent finding: the finding for that property marks the cell. Such a value is read with the rest unless its property is outside dcid syntax or the served origins. A number or a boolean is `not_a_node` with no read. Every other constraint value outside the document is read, whatever its property's range. The check waits on the same build as `GET /api/graph/schema` and refuses with the same `503` and `504` outcomes when the build is not ready or a read fails. A failed read yields no findings.

A constraint value, `stat_type`, `measurement_qualifier` and `measurement_denominator` must each name a stored node typed beyond `ProvisionalNode`, the test the code index export applies to a constraint value in a release. Range and domain rules apply only to a property whose `declared_by` is `"dfo"`, and both follow `subClassOf` over the schema document's nodes alone. The build records which document nodes have a `typeOf`, `subClassOf`, `rangeIncludes` or `domainIncludes` target the graph cannot resolve, which ids it read that the graph answered with nothing, and which range classes are closed: the build listed the whole descendant tree of the class with no truncated listing, and the document has every class in it. A DFO range class is closed when its value list's subclass listings read every subject, and a base range class when its tree also has at most 500 classes below it. On the dev graph `Thing` is the one range class that is not closed. The range rule takes a value's types from its document node or, for a value outside the document, from the check's read. A type is unknown when the graph answers a `typeOf` target it cannot resolve, when the type is outside dcid syntax, or when it is a UN-origin id, whether the document has it or not: the build lists base range classes' descendants on the mixer alone, so it never sees a UN class below one. A UN-origin type the document has still puts the value in range when its ancestry meets a `rangeIncludes` class. A value is in range when a type the document has has a `subClassOf` ancestry in the document that meets a `rangeIncludes` class, whatever its other types. It is outside the range when no type is in range, no type is unknown, every `rangeIncludes` class is closed, and the graph answers no `rangeIncludes` target of the property it cannot resolve: a type outside the document then cannot be a descendant. Otherwise the value gets the warning `range_not_judged` on its cell. A property is outside the domain when the population type is a document node whose ancestry in the document reaches no `domainIncludes` class and is complete: no node on it has a `subClassOf` target the graph cannot resolve, and every parent it reaches is a document node or an id the graph answered with nothing. A population type whose ancestry is incomplete does not get any domain finding, nor does a population type outside the document, nor a property whose `domainIncludes` has a target the graph cannot resolve. A property with no `rangeIncludes` or `domainIncludes` admits anything. A property whose `rangeIncludes` has only a target the graph cannot resolve is ranged. The domain rule covers the measured property and the constraint properties, and is skipped when the row names no population type. A row's `dcid` outside dcid syntax gets `not_a_node`, and the row is then compared with nothing.

The response is `{generation, rows_checked, findings}`. `generation` is the graph generation the rows were checked against, `null` when its token is unknown. `rows_checked` counts the rows checked from the first row of the request. Findings come in row order and are empty when none of the rows checked has a fault. A finding is `{row, field, property, subject, value, served, code, severity}`:

- `row`: the row's index in the request's `rows`.
- `field`: the row member, one of `dcid`, `population_type`, `measured_property`, `stat_type`, `measurement_qualifier`, `measurement_denominator`, `constraint_properties` and `observation_properties`.
- `property`: the constraint or observation property the finding is about, `null` for the other members.
- `subject`: `property` when the finding judges a constraint or observation property itself, `value` otherwise.
- `value`: what the row sent in the judged cell, the property's dcid when `subject` is `property`. For `definition_differs` on `observation_properties` it is the sorted list the row sent.
- `served`: for `definition_differs`, the value the code index serves (a sorted list for `observation_properties`, `null` where it serves none); `null` for every other code.

The route does not set any cache headers.

| Code                      | Severity  | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| :------------------------ | :-------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `node_not_held`           | `error`   | The graph has no node for this well-formed dcid.                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `not_a_node`              | `error`   | A node belongs in the cell, which has a number, a boolean or a string outside dcid syntax.                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `node_untyped`            | `error`   | The node of a constraint value, `stat_type`, `measurement_qualifier` or `measurement_denominator` has no `typeOf`.                                                                                                                                                                                                                                                                                                                                                                                              |
| `node_provisional`        | `error`   | The node of a constraint value, `stat_type`, `measurement_qualifier` or `measurement_denominator` has only the type `ProvisionalNode`.                                                                                                                                                                                                                                                                                                                                                                          |
| `origin_not_served`       | `error`   | The cell is an id of the UN origin, which this deployment does not serve.                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `value_missing`           | `error`   | The row has no measured property, or a constraint property has a `null` value.                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `not_a_property`          | `error`   | A constraint property, the measured property or an observation property is not typed `Property`.                                                                                                                                                                                                                                                                                                                                                                                                                |
| `not_a_class`             | `error`   | The population type is not typed `Class` and is no UN System `series`: a UN-origin id the origin catalogue has as the `populationType` of UN variables, or names as an observation group the registry excludes.                                                                                                                                                                                                                                                                                                             |
| `value_outside_range`     | `error`   | No type of the value the document has reaches the DFO-declared property's `rangeIncludes` by `subClassOf`, every type is known, every `rangeIncludes` target resolves, and the document has the whole descendant tree of every `rangeIncludes` class.                                                                                                                                                                                                                                                       |
| `range_not_judged`        | `warning` | The value's property is a DFO-declared property with a `rangeIncludes`, no type of the value the document has reaches it, and the value cannot be ruled out: the graph answers a `typeOf` target of the value it cannot resolve, a type is a UN-origin id, included by the document or not, or outside dcid syntax, a `rangeIncludes` target does not resolve (a property whose only `rangeIncludes` target does not resolve is ranged), or a `rangeIncludes` class has more descendants than the document has. |
| `property_outside_domain` | `warning` | The population type is a document node whose `subClassOf` ancestry in the document is complete and reaches none of the DFO-declared property's `domainIncludes`, every target of which resolves.                                                                                                                                                                                                                                                                                                                |
| `definition_differs`      | `warning` | The code index serves the row's `dcid` with another value in that cell.                                                                                                                                                                                                                                                                                                                                                                                                                                         |

Within a row, a finding on `dcid` comes first, then the shape fields, in the order `population_type`, `measured_property`, `stat_type`, `measurement_qualifier` and `measurement_denominator`. The constraint properties follow sorted, each property's finding before its value's, then the observation properties in row order, then the `definition_differs` findings in the same field order.

The route's deadline is `GRAPH_SCHEMA_CHECK_TIMEOUT_SECONDS` (30 s) from its start, covering its wait for the build and its reads. Failures beyond `400`: `503 service_unavailable` with `Retry-After: 5` and `cause: {"code": "schema_building"}` while the build runs on past that deadline, `504 timeout` when the build outlives its 60 s deadline or a read passes the route's, a non-retryable `500 internal_error` for a listing at its cap or a document with no DFO declaration, `502 upstream_error` for a DCP 4xx other than 429, a retryable `503` with `Retry-After: 5` for a 429, and a retryable `503` for any other read failure or a saturated executor, as for `GET /api/graph/schema`.

Every check runs as one job on its executor of two workers (`dfo_apis.graph.config.GRAPH_SCHEMA_CHECK_CONCURRENCY`), apart from the four shared DCP-read workers, so at most two checks run at once in a process and a check keeps shared workers free. The job reads, checks and encodes the response. A worker remains occupied until its job returns, even after its request is cancelled or times out, and the reads of a job end by the 30 s deadline. The request answers `504 timeout` at that deadline even while its job runs on. A third check answers retryable `503 service_unavailable` with `Retry-After: 1` and `cause: {"code": "check_busy"}`. The graph can therefore see reads from the four shared workers and the two check workers at once.

A response has at most 2,000 findings and encodes to at most 4 MB (4,000,000 bytes). The check measures each finding as it encodes it and stops before the row whose findings would take the body past either bound, and `rows_checked` counts the rows before it. The first row is always checked, and fits: a finding includes at most a 512-character `property` and four 512-character strings in each of `value` and `served`, 27,829 bytes when every character JSON-escapes to six bytes, so one row's at most 79 findings come to 2.20 MB.

The example sends two rows. `DAC1AidType1010` lies outside the range of `crsPurpose`, and the constraint property `crsPurpos` names no node.

```json
{
  "rows": [
    {
      "population_type": "FinancialFlow",
      "measured_property": "amount",
      "constraint_properties": {
        "crsPurpose": "DAC1AidType1010"
      },
      "observation_properties": []
    },
    {
      "population_type": "FinancialFlow",
      "measured_property": "amount",
      "constraint_properties": {
        "crsPurpos": "CRSPurposeCode12220"
      },
      "observation_properties": []
    }
  ]
}
```

```json
{
  "generation": "graph_<token>",
  "rows_checked": 2,
  "findings": [
    {
      "row": 0,
      "field": "constraint_properties",
      "property": "crsPurpose",
      "subject": "value",
      "value": "DAC1AidType1010",
      "served": null,
      "code": "value_outside_range",
      "severity": "error"
    },
    {
      "row": 1,
      "field": "constraint_properties",
      "property": "crsPurpos",
      "subject": "property",
      "value": "crsPurpos",
      "served": null,
      "code": "node_not_held",
      "severity": "error"
    }
  ]
}
```

---

### `GET /api/graph/json-schema`

Serves the JSON Schema of every request and response body, keyed by name under `schemas`: `health_response`, `resolve_request`, `resolve_response`, `node_response`, `nodes_request`, `nodes_response`, `members_response`, `roots_response`, `source_documentation_response`, `source_catalogue_response`, `schema_response`, `schema_terms_response`, `schema_usage_response`, `schema_node_response`, `schema_check_request` and `schema_check_response`. `capabilities` has the path of the capability document. The document is encoded once when the door is built, answers `public, max-age=300` with a strong `ETag` and a gzip representation, and honours `If-None-Match` with `304`. It changes only with a deploy, and `capability_version` hashes the schemas with their descriptions removed.

---

### `GET /api/graph/capabilities`

Returns deployment capabilities, supported input limits, and the data builds this process serves. The body answers `public, max-age=300` with an `ETag`, or `no-store` while the surface has not published its dependencies or the graph generation is unknown. Both gaps clear on a later read. `coverage_index` names the bound graph release, the build its coverage comes from.

- `capability_version` is a content hash of the limits, door liveness, refusal bodies and wire schemas. It stays put when `data_builds` changes and moves with every schema change, so the examples in this document show it as `graph_<token>`; read the running deployment's value here.
- `data_builds` names the graph generation, the origin catalogue, the coverage index and the code index in use. Each is `null` where it is unknown or absent. They change without a deploy.
- `kinds` is the closed list of 16 kinds the node route and resolve classify by, and `resolve_kinds` the ten that a resolve `kinds` filter accepts.
- `node_shape_gaps` lists the member paths the node route names in `gaps` on every node that includes the member: `stat_var.definition.measure.definition`, since no graph node has a measure's definition.
- `source_document_gaps` lists the member paths the documentation route always empties.
- `caps` publishes the enforced limits.

The example comes from the app built with `make_client` and the restrictive test catalogue. `build` is `unknown` outside an image.

```json
{
  "capability_version": "graph_<token>",
  "build": "unknown",
  "data_builds": {
    "graph_generation": null,
    "origin_catalogue": "restrictive-catalogue-6fde3fb68115",
    "coverage_index": null,
    "code_index": "1be06f70b06f447fbc48644d99f3d023f30bf8987b2ccdf0b82c6ca73228e7e7"
  },
  "doors": [
    { "name": "resolve", "live": true },
    { "name": "node", "live": true },
    { "name": "members", "live": true },
    { "name": "roots", "live": true },
    { "name": "sources", "live": true },
    { "name": "json_schema", "live": true },
    { "name": "schema", "live": true }
  ],
  "kinds": [
    "country",
    "continent",
    "subregion",
    "continental_union",
    "place_other",
    "aggregate",
    "organisation",
    "group",
    "stat_var",
    "code_system",
    "code",
    "unit",
    "source",
    "dataset",
    "provenance",
    "other"
  ],
  "resolve_kinds": [
    "country",
    "continent",
    "subregion",
    "continental_union",
    "organisation",
    "aggregate",
    "place_other",
    "group",
    "code",
    "other"
  ],
  "recipe_classes": [],
  "node_shape_gaps": ["stat_var.definition.measure.definition"],
  "source_document_gaps": [
    "scope_and_units.countries",
    "usage.api_access",
    "usage.python"
  ],
  "source_catalogue_curated": true,
  "caps": {
    "node_pool_size": 4,
    "resolve_timeout_seconds": 30,
    "node_timeout_seconds": 10,
    "max_dcid_chars": 512,
    "max_node_batch_dcids": 50,
    "max_check_rows": 2000,
    "max_check_constraint_properties": 16,
    "max_check_observation_properties": 4
  }
}
```

---

### `GET /api/graph/healthz`

Reports operational status, the running build commit, and the deployment capability version token, the same value `GET /api/graph/capabilities` serves.

```json
{ "status": "ok", "build": "unknown", "capability_version": "graph_<token>" }
```

---

## Configuration

The Graph API reads environment variables during module initialisation and application startup:

| Variable                             | Type    | Default                 | Description                                                                                                                                                                                                                                                                                                        |
| :----------------------------------- | :------ | :---------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `DFO_GRAPH_SURFACE`                  | Boolean | `false`                 | Mounts the Graph surface on the root FastAPI application (`1` or `true`).                                                                                                                                                                                                                                          |
| `GRAPH_DCP_BASE_URL`                 | String  | _(Required if enabled)_ | Base URL for the upstream Data Commons Platform instance. The mixer serves SDMX under the same root, so the SDMX availability reads use it too.                                                                                                                                                                    |
| `GRAPH_DCP_TOKEN`                    | String  | `""`                    | Optional access token sent via `x-graph-token` header to DCP and to its SDMX root.                                                                                                                                                                                                                                 |
| `GRAPH_NODE_POOL_SIZE`               | Integer | `4`                     | Worker count of the DCP-read executor. It admits one read per worker and refuses the next with `503`.                                                                                                                                                                                                              |
| `GRAPH_RESOLVE_TIMEOUT_SECONDS`      | Integer | `30`                    | Request timeout for `/api/graph/resolve`.                                                                                                                                                                                                                                                                          |
| `GRAPH_NODE_TIMEOUT_SECONDS`         | Integer | `10`                    | Request timeout for `/api/graph/node/{dcid}`, `/api/graph/nodes`, `/api/graph/documentation/{dcid}`, the label and facet reads of `/api/graph/node/{dcid}/members`, and the build wait of `GET /api/graph/schema`, `/schema/terms`, `/schema/terms/un_system`, `/schema/usage/base` and `/schema/usage/un_system`. |
| `GRAPH_SCHEMA_CHECK_TIMEOUT_SECONDS` | Integer | `30`                    | Request timeout for `POST /api/graph/schema/check`, covering its wait for the schema build and its reads of up to 200 ids in at most 596 POSTs.                                                                                                                                                                    |
| `GRAPH_PROVENANCE_DOC_CACHE_SIZE`    | Integer | `512`                   | Most source documents `/api/graph/documentation/{dcid}` keeps in its cache at once.                                                                                                                                                                                                                                |
| `GRAPH_NODE_ENTRY_CACHE_SIZE`        | Integer | `2048`                  | Most built node entries the node routes keep in their cache at once.                                                                                                                                                                                                                                               |
| `GRAPH_SDMX_TIMEOUT_SECONDS`         | Integer | `30`                    | HTTP timeout of the UN deployment's SDMX client the node reader uses.                                                                                                                                                                                                                                              |
| `UN_GRAPH_BASE_URL`                  | String  | UN System Data Commons  | API root for `undata/` dcids (`https://unsd-datacommons.gcp.un-icc.cloud/core/api`), shared with every surface and the origin catalogue job.                                                                                                                                                                       |
| `GRAPH_RELEASE_URI`                  | String  | _(Required)_            | Graph release root; the code index and the coverage behind currencies, granularity and variable availability come from the release the pointer names. A missing or unopenable release fails startup.                                                                                                               |
| `ORIGIN_CATALOGUE_URI`               | String  | _(Required)_            | Origin catalogue root. A missing or unloadable catalogue fails startup.                                                                                                                                                                                                                                            |

---

## Error handling

Errors use RFC 9457 problem detail envelopes:

| HTTP Status | Problem Code (`code`) | Trigger Condition                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Pointer                                                                                                     | Retryable |
| :---------- | :-------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------- | :-------- |
| `400`       | `request_invalid`     | Malformed request body, text length exceeding 200 characters, batch size outside 1–25, extra keys, or `code_system` without `code` in `kinds`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | The offending body field, named by the platform's request validation (e.g. `/texts/0`, `/code_system`). | No        |
| `400`       | `request_invalid`     | `dcid` path parameter exceeding 512 characters.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | `/dcid`                                                                                                     | No        |
| `400`       | `request_invalid`     | `POST /api/graph/nodes` with `dcids` outside 1–50 entries, a malformed or over-long dcid, or extra keys.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | The offending body field (e.g. `/dcids/0`).                                                                 | No        |
| `400`       | `request_invalid`     | `GET /api/graph/node/{dcid}/members` with a `limit` outside 1–1000, a `relation` a stored node lacks, a cursor that does not decode or belongs to another walk, a `projection`, `as_of` or filter the relation does not take, or an `as_of` on an undated membership.                                                                                                                                                                                                                                                                                                                                                                                              | `/limit`, `/relation`, `/cursor`, `/projection`, `/as_of`, or the filter's name.                            | No        |
| `400`       | `request_invalid`     | `as_of` on `GET /api/graph/node/{dcid}` for a membership that records no dates.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | `/as_of`                                                                                                    | No        |
| `404`       | `node_not_held`       | Requested DCID does not exist in the upstream DCP graph, including a `GET /api/graph/node/{dcid}/members` dcid absent from the deployment.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | `/dcid`                                                                                                     | No        |
| `400`       | `request_invalid`     | `GET /api/graph/documentation/{dcid}`'s `dcid` exists, but is neither a `Dataset` nor a `Provenance` node, including a `Source` dcid.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | `/dcid`                                                                                                     | No        |
| `503`       | `service_unavailable` | the endpoint read more than 256 children for a Dataset, or received a surviving `nextToken`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | None                                                                                                        | No        |
| `404`       | `not_found`           | Unmatched route or empty DCID path parameter (`/api/graph/node/`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | None                                                                                                        | No        |
| `404`       | `not_found`           | `GET /api/graph/schema/terms/un_system` on a deployment that does not serve the UN origin, with `cause.code` `origin_not_served`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | None                                                                                                        | No        |
| `404`       | `not_found`           | `GET /api/graph/schema/usage/un_system` on a deployment that does not serve the UN origin, with `cause.code` `origin_not_served`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | None                                                                                                        | No        |
| `404`       | `not_found`           | `GET /api/graph/schema/node/{dcid}` for a UN id on a deployment that does not serve the UN origin, with `cause.code` `origin_not_served`, or for a node no deployment it reads has, with `cause.code` `node_not_held`.                                                                                                                                                                                                                                                                                                                                                                                                                                         | None                                                                                                        | No        |
| `400`       | `request_invalid`     | `POST /api/graph/schema/check` that is not JSON, with `rows` missing, empty or over 2,000 entries, an unknown member, a row over 16 constraint properties or 4 observation properties, a string over 512 characters, or a constraint value that is a number past plus or minus 2**53, `NaN` or an infinity. A row's content is never refused. Its faults are findings.                                                                                                                                                                                                                                                                                           | The offending body field, naming the row (e.g. `/rows`, `/rows/37/constraint_properties`).                  | No        |
| `503`       | `service_unavailable` | A schema route's wait passed while the build runs on (`cause.code` `schema_building`), or two schema checks already run in the process (`cause.code` `check_busy`). The first sends `Retry-After: 5`, the second `Retry-After: 1`. A schema route's graph read still answering `429` (`cause.code` `upstream_rate_limited`) sends the graph's `Retry-After`, 5 where it names none. `GET /api/graph/schema/terms/un_system` with no body served yet, when a UN listing names no UN term (`cause.code` `listing_incomplete`) or the UN front door still answers `429` (`cause.code` `upstream_rate_limited`), sends the seconds left on the kept refusal. | None                                                                                                        | Yes       |
| `500`       | `internal_error`      | A schema build's Class or Property listing reached its cap, or its document has no node DFO declares. Under a known generation the schema, terms and check routes answer it for 60 s, and the first request after that builds again, so a retry within the 60 s gets the same 500 and a fault that lasts refuses again. Under an unknown generation the next request builds again.                                                                                                                                                                                                                                                                             | None                                                                                                        | No        |
| `502`       | `upstream_error`      | DCP read failure with a 4xx upstream response status.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | None                                                                                                        | Yes       |
| `503`       | `service_unavailable` | Upstream 5xx or network errors, every DCP-read worker busy, the surface still starting or shutting down, no membership policy published, or a `facets` request whose node types were not read by the deadline.                                                                                                                                                                                                                                                                                                                                                                                                                                                   | None                                                                                                        | Yes       |
| `504`       | `timeout`             | Resolution, node lookup (single or batch), a schema node view, source documentation read, a schema build past its 60 s deadline, or a schema check's reads past `GRAPH_SCHEMA_CHECK_TIMEOUT_SECONDS`.                                                                                                                                                                                                                                                                                                                                                                                                                                                            | None                                                                                                        | Yes       |
| `500`       | `internal_error`      | Unhandled internal or executor failures.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | None                                                                                                        | No        |

The 502, 503, and 504 refusals describe an infrastructure outcome with no request field at fault, and have no pointer.
