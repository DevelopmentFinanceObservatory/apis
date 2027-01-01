# Rolling vectors

`rolling-vectors.json` records what `dfo_frame_grammar.rolling` returns, so that a service which resolves a relative period in another language or repository can check that it gets the same one. `packages/frame-grammar/tests/test_rolling.py` runs the implementation against every vector.

The file is one JSON object with `format_version` (`1`), `anchor_rule`, the value of `ANCHOR_RULE` the vectors were recorded under, and two lists of vectors. Every vector has a unique kebab-case `name` and exactly one of `expected` and `error`. `error` is `rolling_anchor_unresolved`, `rolling_grain_unsupported` or `invalid_time_period`.

- `latest_anchor`: `populations` is a list with one object per population, which maps a series key to the periods the series has. `expected` is `{"period", "left_out"}`, where `left_out` lists `[population index, series key]` pairs in population order, then in the series order of the population's object.
- `shift_period`: `period` and an integer `offset`, and `expected` is the shifted period. Anything but an integer raises `TypeError`, so a caller that reads `-1.0` from JSON converts it first.

To add a vector, add the record to its list and run the test. **Changing the `expected` or `error` of an existing vector changes what "latest" means, so it needs a new `ANCHOR_RULE`.**
