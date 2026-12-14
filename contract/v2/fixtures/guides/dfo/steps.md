# run_steps

`inputs` maps a name to a dataset id, or to `{"dataset": ..., "version": ...}` for a fixed
version. `steps` run in order. Every step names itself with `as`, and the last step is the
output. A step reads `input` (an input name or an earlier step's `as`).

| op        | arguments                                                    |
| --------- | ------------------------------------------------------------ |
| rank      | input, by (`value`), order (`desc` or `asc`), limit, period  |
| aggregate | input                                                        |
| share     | input, of, by, operation (`share` by default, or `quotient`) |
| growth    | input, period                                                |
| compare   | input, of, operation (`difference` by default, or `sum`)     |
| join      | input, of                                                    |
| filter    | input                                                        |

`period` is a year, `"latest"`, `{"latest": -1}` for the year before the latest, or
`{"last": 3}`. `growth` gives each series' change from its first to its latest period.
