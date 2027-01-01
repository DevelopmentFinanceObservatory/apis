# Identity (v1)

This document specifies what the slot bindings, facet bindings and open roles of a spec1 identity denote: which code, or set of codes, a client asks for. `packages/spec-kit/src/dfo_spec_kit/identity/core.py` implements spec1.

**Document version:** `2.0.0`. This number is hashed into nothing.

## Precedence

`vectors/identity/*.json` is the specification of bytes and ids: the `canonical_bytes` and `spec_id` of an input, and the inputs that refuse with their `failure_category`. Where this document and the vectors disagree on those, **the vectors win**.

A vector cannot pin what a binding denotes, since that concerns what is retrieved and exported. This document is the only normative source for it.

## Binding states and their denotation

A slot binding declares one of four states:

- **`unbound`** denotes any value, or the absence of one. It places no constraint on the property.
- **`value(ref)`** denotes `ref` and every code beneath it in the code system's declared hierarchy. In a flat system, or for a code with no descendants, that is `ref` alone.
- **`exact(ref)`** denotes `ref` alone and never its descendants. A client that wants only the rows recorded against a parent code, without its subtree, states `exact`.
- **`set(refs)`** denotes the union of `value(ref)` for each `ref` in `refs`. A set of one member denotes the same as `value`, so the identity core collapses it to `value` before hashing.

The hierarchy is the code system's declared parent and child relation, the one a client browses. This document enumerates no hierarchy.

## `exact(L)` and `value(L)` on a leaf: distinct identities, one denotation

For a code `L` with no descendants, `exact(L)` and `value(L)` denote the same codes and are two identities with two ids. A `spec_id` names a request as asked and not the codes it resolves to, so two requests may resolve to the same codes. `binding-states-exact` and `binding-states-value-diverges-from-exact` pin this.

## Slot refs are bare dcids

The `ref` of a `value` or `exact` binding, and each member of a `set`, is a bare dcid in NFC: non-empty, within the string-length limit, and with no whitespace, no Unicode control or format character, and no `:`. A `dcid:` prefix is refused and not stripped, because stripping it would mint an identity for a code the caller never named.

## A null facet ref

On the `measurementMethod` and `unit` axes, a facet's `value` binding may have `"ref": null`. It denotes the facets that declare no value on that axis. An unbound axis admits every facet, so the two mint different ids.

A `provenance` binding refuses a null ref, since every facet has a provenance. A member of a facet `set` and a slot binding refuse it too.

## The national-currency binding

On the `unit` axis, a facet's `value` binding may have `"national_currency": {"role": R}`, with `R` one of `observationAbout`, `origin` and `destination`. At each entity bound to role `R`, it denotes the facets whose unit is the one currency the graph's `nationalCurrencyOf` names for that entity, served as published. A consumer keeps one provenance and one measurement method across the entities. An entity that the graph maps to no currency or to several, and one with no facet in its currency, are coverage gaps and are never converted.

The conversion request `{"currency": {"role": R}, "prices": ...}` names the same currency and converts each row into it, so it is a different ask with a different id. The national-currency binding has no `prices`, since a currency unit states no price basis.

A `value` binding has exactly one of `ref`, `request` and `national_currency`. A `provenance` or `measurementMethod` binding refuses `national_currency`, and so does a facet `set`, which cannot pair an entity with its currency. A role outside the three is refused.

## Open roles

The optional top-level `open_roles` member lists flow roles from the closed set `origin` and `destination`. An open role denotes every member of that role with data, each as its separate series. A role absent from both `entities` and `open_roles` denotes the total, where the source publishes one across the role's members. The two mint different ids.

The members of a role are the parties the measure counts. A consumer may declare that a measure counts only parties of some classes: official development assistance counts official donors, so an open origin on it leaves out a private foundation that reports to the same table. That declaration leaves the identity unchanged and must be stated in the answer that reads it. A party of a class the measure does not count has no data on it, whether the role is open or `entities` names the party.

The identity core sorts and de-duplicates the list. An empty list and an absent member are both left out of the projection, and mint one id. It refuses as `schema_violation`:

- a role that `entities` also binds, since a role cannot ask for named members and every member at once. The check compares literal keys, so a consumer whose `entities` keys spell an axis another way checks the overlap by axis;
- a non-empty list on a pinned `stat_var` shape, whose StatVar already fixes its roles.

## Documents minted before this revision

No `spec_id` moves under this revision, and every stored document still verifies. The identity core refused a null ref, `national_currency` and `open_roles` before they were added, so no older document has one.

Where reading `value` as the whole subtree changes the rows a consumer serves, its content version changes and the `spec_id` does not.

## Scope

Projection, canonicalisation, the limits and every other refusal are specified by the vectors and `core.py`. Two gaps remain. The dcids in `entities` follow the bare-dcid rule and are not yet checked against it. A code system's hierarchy is graph data that no fixture can pin.

## Document versioning

- **Major**: a change to what an existing binding state denotes, or the removal of a state.
- **Minor**: an addition that alters no existing denotation, such as a new state, or a new top-level member that is left out of the projection when empty.
- **Patch**: a change of wording.
