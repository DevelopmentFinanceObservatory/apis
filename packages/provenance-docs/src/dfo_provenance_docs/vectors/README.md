# Provenance documentation vectors

The vectors of the grammar in the package README, one JSON file named `<id>.json` per case. `provenance-docs-vector.schema.json` gives the record. They ship as package data.

`input` is the property value as the graph stores it: the body of a JSON string, with every quote written as `\u0022`. A `decode_mcf_text` vector decodes it. Every other vector decodes it and runs the parser that `function` names, so it can also fail as `undecodable`. A record has exactly one of `expect`, in the shape of the function's result, and `error`, `{"reason", "line"}`.

## Adding a vector

1. Write the Markdown and encode it with the import pipeline's `escape_markdown`. Drop the outer quotes and store the result as `input`. `tests/test_vectors.py` has a copy of the encoder.
1. Write `expect` or `error` from the rules, never from the implementation's output.
1. Run `uv run contract/tools/validate_provenance_docs_vectors.py` and the package's tests. Every reason needs a rejecting vector and every function an accepting one.
