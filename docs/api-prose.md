# API prose

How to write the summaries, descriptions and examples in the OpenAPI document. The website publishes this document at `/openapi.json` and builds its API reference from it, one page per operation, so every string below reaches readers. `tests/platform/test_openapi_prose.py` enforces the rules a test can check.

## Where each string comes from

| OpenAPI member                | Source in the code                                          |
| ----------------------------- | ----------------------------------------------------------- |
| Operation `summary`           | `summary=` on the route decorator                           |
| Operation `description`       | `description=` on the route decorator                       |
| 2xx response `description`    | `response_description=` on the route decorator              |
| Parameter `description`       | `description=` in `Query`, `Path` or `Header`               |
| Schema property `description` | `Field(description=...)` on the model field                 |
| Schema `description`          | the model's docstring                                       |
| Tag `description`             | `Surface.description`                                       |
| Error response descriptions   | `_install_problem_details_openapi` in `dfo_platform/app.py` |

FastAPI fills a missing summary with the handler's name in title case ("Get Code") and a missing description with the handler's docstring. Both read badly: handler names are internal, and docstrings in this repository are written for maintainers. Set `summary=` and `description=` on every route, and keep the docstring for maintainers. The test fails on a route that sets no `summary=` or whose description equals its docstring.

A model's docstring is public, since Pydantic copies it into the schema. Write it for the API reader, and put maintainer notes in a `#` comment inside the class body.

## Operation summaries

A summary names the task in a few words. It is the page title and the sidebar entry.

- Write an imperative verb and its object, in sentence case: "Mint a dataset", "Look up a code", "List a node's members".
- Keep it to 60 characters with no closing full stop. The test enforces both.
- Use the reader's noun. Write "dataset" and "share", and leave out route jargon such as "door" or "envelope".
- Give each operation of a surface its own summary, so two sidebar entries never read the same.

## Operation descriptions

A description is Markdown, in full sentences. Cover four things, in this order, and leave out any that do not apply.

1. What it returns. Open with a sentence that names the response: "Return the registry entry for a code."
2. When to use it. Name the neighbouring route a reader might confuse it with, and say which to choose.
3. Limits. State caps, page sizes, timeouts, cache lifetimes and daily allowances as numbers, and name the capabilities route where a deployment sets them.
4. Errors worth knowing. Explain the conditions behind a refusal that its code cannot show, such as which input triggers it, which limit it enforces, or what a client does next. For example: "A query longer than `max_query_chars` in the capabilities answers `422` with code `query_too_long`." The generated error responses name every code the registry binds to the route, with its status and meaning, so leave out a code that needs no such explanation.

Keep module, function and environment variable names out. Refer to other routes by method and path, and to body members in backticks.

`/codes/{code}` in `dfo_platform/app.py` (`_CODES_ROUTE_DESCRIPTION`) shows the form.

## Parameters

Every path, query and header parameter needs a description. Say what the value identifies or limits, its format, and what leaving it out does: "the most entries the page holds, 1 to 500, or 100 when left out".

## Field descriptions

A field description is a lowercase phrase with no closing full stop, as most fields already have. Further sentences follow a full stop, and the last one also ends without one.

- Give the unit or format: "US dollars at current prices", "an ISO 8601 date", "a JSON Pointer (RFC 6901)".
- List allowed values and what each means: "`refusal` for a code that fails a request, `warning` for one that flags a result the API still serves".
- Say what null, an empty list or an absent member means: "null when the registry lacks the code". A reader cannot tell "unknown" from "none" without it.
- Name related members in backticks: "present with `alternatives`".
- Give limits as numbers: "at most 10".
- Leave out what the type already says. "a boolean" or "the list of items" adds nothing.

`dfo_platform/problem.py` and `dfo_platform/codes.py` show the form.

## Tags and responses

A surface's `description` becomes its tag text: one or two sentences on what the surface is for, starting with a verb. Write `response_description=` as a sentence-case sentence naming the body: "The code's registry entry."

The platform writes each error response from the code registry (`_install_problem_details_openapi` in `dfo_platform/app.py`): one response per status the registry binds codes to on the route (its method and path, among the operations its endpoint's mappings list), listing each code with its meaning, and a `default` response naming the codes any route can answer with. A code's meaning is its registry definition. Where that definition misleads on the routes the code is bound to, give the code its own meaning in `_CODE_MEANINGS` beside it. A response the route declares keeps its description above the list unless a listed meaning repeats it.

## Examples

Use OpenAPI-only examples: `Body(openapi_examples=...)` for a request body, and `responses={200: {"content": {"application/json": {"example": ...}}}}` on the decorator for a response. `Field(examples=...)` writes the example into the model's JSON Schema, and `strip_schema_annotations` (`dfo_platform/schema_annotations.py`) keeps `examples` in the capability token's hash, so the surface's token moves and its pinned version test fails.

Take each example from a recorded response or a test fixture, so its ids resolve and its values match what the API returns. Trim long lists to two or three items.

## Capability tokens

Rewording a description or title leaves every capability token unchanged, because `strip_schema_annotations` removes `description` and `title` before hashing. Presentation's token also hashes its release document, whose schemas keep their wording (`presentation_api/version.py`). After a prose change, run the surface's version test to confirm its token held: `tests/platform/test_platform_version.py`, `tests/datasets_api/test_capability_version.py`, `tests/graph_api/test_version.py` or `tests/presentation_api/test_capability_version.py`.

## Enforcement

`tests/platform/test_openapi_prose.py` checks the surfaces listed in `PROSE_ENFORCED`, by key in `PUBLISHED_SURFACES`, the prefixes the website publishes. For each, every operation needs a `summary=` of up to 60 characters and a `description=`, every parameter a description, and every field of every schema those operations reach a description, inline objects included. Add a surface to `PROSE_ENFORCED` in the change that completes its prose. Error schemas such as `ProblemDetails` are reached from every operation, so `codes` already covers them.
