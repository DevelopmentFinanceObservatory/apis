# Rulings on the gaps C1 found (settled before C2)

C1's report is `/home/user/apis/docs/design-review/experiments/contract-trial/report.md`. Its OpenAPI document is the shape reference for the mock. These rulings change it.

1. `next` is a list everywhere (answer, refusal, problem, version facts). An item is `{tool, method, href, body}`. `tool` is optional and names the MCP tool that makes the same request. The member is not called `action`, because `action` means `retry`, `fix` or `stop`.
2. Presence. A response omits a member that has no value. Always present: answer `release`, `question`, `status`, `parts`. Part `index`, `status`. Refusal and problem `code`, `action`. Version `id`, `dataset`, `built_at`, `coverage`, `series`, `series_total`, `files`. Job `id`, `status`. Card `id`, `kind`, `revision`.
3. `structuredContent` is the body of the last route the tool called. For `get_data` on a version it is the version facts with `kept` and `expires_at` added.
4. A part has an optional `edit` member with the `set` an edit applied. A text edit the dataset cannot serve is a `200` answer whose part has a `refusal`. A `set` edit the dataset cannot serve (route 5) is a `422` problem.
5. Route 8 ignores its body whatever the `Content-Type`.
6. `304` on `If-None-Match` applies to the stored and short classes only.
7. A candidate's `dataset` is a reference `{id, href}`, as in a part.
8. A `412` problem has `current`, the current `ETag`.
9. `PATCH` on a card answers `200` with the card and a new `ETag`. `DELETE` answers `204`. Either without `If-Match` answers `428 precondition_required`.
10. Route 18 with `format=png` returns the image bytes: stored class with `revision=`, short class without. Route 13 with `format=parquet` answers `302`, `no-store`, as files do.
11. An anonymous build stops at 100,000 rows or 40 source requests.
12. `priority=background` is a query parameter of the version request.
13. The MCP hints of `refine` and `get_data` are `idempotent`. They store a definition, so they are not read-only.
14. A dataset's `expires_at` is when its definition expires (12 months after its last version request).
15. The quickstart answer example gains the part's `sentence`.
16. Appendix C gives every new code its status and action.
17. The other shapes C1 guessed (derive step arguments, card `select`, node shapes, facts members, the service document, stream payloads) stand as guessed for the mock. They are settled from today's code in step 2 of the plan.
18. 05 gives the seven tools a description and no input schema. The mock defines one for every tool (closed, minimal, argument names taken from the descriptions' own words). The schemas are a product of the trial.
