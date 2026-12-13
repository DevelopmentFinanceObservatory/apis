# Rulings: names, 13 December 2026

The owner settled these names on 13 December 2026. They apply on top of `rulings.md` in this directory. Editors write the design with these names as plain fact, with no history of the change. The writing rules at the end of `rulings.md` bind every editor.

Route numbers do not change.

## N1. The question route

`POST /v2/answers` (route 4) is `POST /v2/search/resolve`. `search` is the area and `resolve` the operation, as in today's `POST /api/v1/search/resolve`. Bodies, the stream, statuses and limits are unchanged.

The thing it returns is still called an **answer**, the name today's SDK already uses for it. Part statuses stay `definite`, `candidates`, `no_data` and `unsupported`. The metered class stays `answer`. The MCP tool stays `search`, and the SDK method stays `search()`.

Change only the path. Every `/v2/answers` becomes `/v2/search/resolve`. Do not rename the noun "answer", the Answer resource heading, the answer memo, or any use of "answers" as a verb ("the route answers `410`").

## N2. The reference graph

Routes 13, 14 and 15 move under `graph`, with `node` singular:

- `/v2/nodes` is `/v2/graph/node`
- `/v2/nodes/detail` is `/v2/graph/node/detail`
- `/v2/nodes/members` is `/v2/graph/node/members`

Query parameters are unchanged. The later routes `/v2/model` and `/v2/checks` are `/v2/graph/model` and `/v2/graph/checks`. The concept is still called a **node**. If a document writes these paths in another form, apply the same prefix change, `/v2/nodes` to `/v2/graph/node`, and report it.

## N3. Component in place of card

The concept **card** is **component**, today's name for it.

- Routes 16 to 20: `/v2/cards` is `/v2/components`, and `/v2/cards/{id}` is `/v2/components/{id}`.
- Ids: `card_` plus ULID is `comp_` plus ULID.
- Prose: card is component and cards are components, in every form: a `source` component, a live component, a fixed component, a guest's components, a `page` component that orders components. The `kind` values (`line`, `bar`, `number`, `table`, `note`, `source`, `page`) are unchanged.
- Names built on the word: the problem code `card_withdrawn` is `component_withdrawn`, the token scope `cards` is `components`, the metered class and `daily_count` class `card` is `component`, the MCP `chart` argument `card` is `component`, the operator command is `admin withdraw comp_...`, and any field or link member named `card` or `cards` is `component` or `components`. Report every such name you change, so the trial files can follow.
- The glossary row is named component. Its "today's names" column loses `component`, since that name stays, and keeps share, composition and slot.
- The MCP tool stays `chart`. Its description and the tried tool texts say "component" where they said "card". Those reworded texts join the list agents have yet to try.
- The resource heading "Card" is "Component", and journey (g) is "Component and page".

"Card" must not survive in 05, 06, 07, the README or the appendices, except inside a quoted record of an earlier experiment's result where the document reports what was tried.

## N4. Three smaller renames

- The dataset member `newest_version` is `latest_version`. Prose that says "newest version" for that member says "latest version".
- The answer member `read_on` is `as_of`.
- Route 11's path segment `rows` is `data`: `GET /v2/datasets/{id}/versions/{cv}/data`. `format=` is unchanged. The JSON form is still a paged preview of rows, and `rows_sha256` keeps its name.

## N5. Names that stay

`get_skill`, `run_steps`, `chart`, `refine`, `describe`, `keep()`, `kept`, `sentence`, the `spec_`, `cv_` and `job_` prefixes, and every other field. Step 2's trial tries `analyze` and `derive` against `run_steps`, and `create_component` against `chart`, before any of those is changed. Say so where step 2's trial is described ([07] step 2, [05] the paragraph that lists what the trial re-runs).

## N6. Where the decisions are recorded

- [05] section 9 gains one line for each of N1, N2 and N3, with the alternative and the reason. N1: the alternative was `/v2/answers`. The route does not return a figure and has no stored resource behind it, and the tool and the SDKs already say search. N2: the alternative was `/v2/nodes` at the top level. `graph` gives the later model and checks routes a home, and `/v2/model` alone reads as an AI model. N3: the alternative was `card`. Component is today's name, so first-party consumers rename nothing, and it carries no flavour of one website.
- [05] section 12's decided list and [07] section 14's decided list gain the four naming decisions (N1 to N4) as decided by the owner. Update the count in 07 section 14.
- [R] The README's summary uses the new names wherever it names a route or the concept.

## Checks for every editor

After editing, these must print nothing for your files, or you explain each hit:

```
grep -n -w -i "card\|cards" <file>
grep -n "card_\|/v2/cards\|/v2/answers\|/v2/nodes\|/v2/model\|/v2/checks\|newest_version\|newest version\|read_on\|/rows" <file>
```

Then prettier and vale as in `rulings.md`. Vale may object to a new word. Fix what your edit introduced, and report any rule that objects to "component" itself.
