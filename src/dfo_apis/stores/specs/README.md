# `spec_registry`

`spec_registry` stores dataset specification definitions and checks their identity. It has no HTTP code. `/v2` stores and reads definitions through it, and the build workers read them.

A `spec_id` is `spec_` plus the first 32 hex characters of the SHA-256 of the identity document, projected and serialised as canonical JSON (RFC 8785) by `dfo_spec_kit.identity`. Only identity fields count, so execution and presentation options do not move an id.

## Decisions

- **A collision is quarantined, never resolved.** Different bytes under one id commit nothing to the registry, store both in `identity_quarantine` in a separate transaction, log `identity_collision_quarantined` and raise. Every later read or registration of that id, or of an id bound to it, refuses `identity_quarantined`.
- **Posted and served ids are bound.** A posted identity can differ from its canonical served form, so `spec_alias` records each pair and reads under the posted id follow it.
- **Identity bytes are written once,** and definitions are kept per schema version, so a definition can evolve under one id.
- **Each version 2 registration writes a dataset row,** so a registered id without one had its definition removed by the daily delete.

## Names, aliases and taxonomy files

Identity version 2 canonicalisation writes each node under its first name, which `taxonomy/aliases.json` maps every later name to. **A first name never changes.** An alias row maps a new name to a first name, and its key is a name no identity has used: the served graph does not have it when the row lands, and never had it. So stored ids do not move, and the new name mints the id of the first name.

**Order:** a rename puts its row in an image that takes traffic before the graph release that adds the new name is published. Otherwise the serving image issues ids under the new name, the next deploy's store check refuses the row, and the two names keep two ids.

CI (`contract/tools/validate_identity_rules.py`, run by `contract/tools/validate_all.sh`) refuses, against the pull request's base, a table that drops a row, changes a first name, keys a row by a first name, or adds a key the working taxonomy states. No CI job reads the graph, so the author runs this for each key the check lists as added, against the graph release the change serves with.

```sh
curl -sS -X POST "$SEARCH_GRAPH_BASE/core/api/v2/node" \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
  -H "x-graph-token: $SEARCH_GRAPH_TOKEN" -H 'content-type: application/json' \
  -d '{"nodes": ["<key>"], "property": "->typeOf"}'
```

A key the graph lacks answers `{"data": {"<key>": {}}}`, and one it has lists `arcs`. The key must also be neither a party the code index lists (`CodeIndex.parties`) nor a provenance it declares, checked against the bound release's index, since the graph check accepts those with no graph read. A key that fails any test stays out of the table.

The deploy's store check (`held_digests`) refuses, with `alias_key_held` and exit 5, an image whose alias key names an identity the store holds. Remove the row, and the two names keep two ids. The check sees only the stores this service reads, and the graph read cannot see a name the graph has since dropped. Where a broken row slips through, a document a caller saved (a website permalink, a dfo-ai request, an SDK script) takes the first name's id when posted again, so its id moves.

Ids also depend on two taxonomy files, under which definitions are canonicalised. `taxonomy/cutover.json.gz` is frozen: once committed, its content never changes. `taxonomy/working.json.gz` only grows: a family may gain members and datasets as `Taxonomy.check_extension` allows, and no family or binding it states changes or goes. `scripts/identity_taxonomy.py --write` writes both on the first export, and after that replaces the working file alone. The same CI check refuses a changed cutover file, a working file that does not extend the base's, and a checkout missing any of the three files.

## Traps

- A definition that states a family reads its members from the working taxonomy when it builds, so a taxonomy change to that family changes the rows of a base built after it, by design.
- The identity document is limited to 65,536 bytes as compact JSON.
- All operations are synchronous.
