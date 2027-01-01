# Step and description vectors

One JSON file named `<id>.json` per case. `descriptions-vector.schema.json` gives the record. They ship as package data.

`input` is checked against the schema that `schema` names, `steps` or `description`, and then against the structure rules of the package README. A record has exactly one of:

- `expect: "accept"`.
- `error`: `{"by": "schema"}`, or `{"by": "structure", "reason", "step"}` when the input passes its schema and breaks a structure rule. `step` is 0-based, or `null` for a rule that concerns no single step.

To add a vector, write the input and decide the verdict from the schemas and the README. Then run `uv run contract/tools/validate_descriptions_vectors.py` and the package's tests. Every structure reason needs a rejecting vector, and each schema an accepting and a rejecting one.
