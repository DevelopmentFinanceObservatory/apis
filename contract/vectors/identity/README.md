# vectors/identity

Conformance vectors for the `spec_id` of a dataset request: projection, JCS canonicalisation and SHA-256 minting. **This suite is normative.** Where an implementation or this repository's prose disagrees with a vector, the vector wins.

There are 137 vectors, 58 positive and 79 negative. `contract/schemas/vectors/README.md` states the record format, the failure categories, the limits and how to add a vector. `contract/docs/identity-v1.md` states what the bindings denote, which no vector can pin.

Run `uv run contract/tools/validate_vectors.py` after an edit.

- **Entity role keys are open.** The identity core canonicalises the keys a spec declares and imposes no role vocabulary. The flow examples use `origin` and `destination`, with `observationAbout` for an observed subject.
- **Currency roles are closed.** The role of a unit request's `currency` is one of `observationAbout`, `origin` and `destination`. Whether the spec's shape declares that role is a check for the consumer.
