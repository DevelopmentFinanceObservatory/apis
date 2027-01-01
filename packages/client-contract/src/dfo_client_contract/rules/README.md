# Client rules

The rules that every DFO client follows, and the analysis rules whose results a client reads. Each rule's vectors are in `<rule>.json`, validated by `rules.schema.json`, which describes their members.

A client implements the rules for what its runtime can do. Python implements all the client rules, from `credentials-path` to `role-keys`. TypeScript implements the key, credentials and base URL rules in Node, the variables of `timeout-and-retries` in Node and its arguments everywhere, and `reading-order`, `client-identity` and `role-keys` everywhere. A browser uses the key sources it has. Only Python keeps files on disk, so only it implements `cache-dir`.

DFO applies the last three rules, `output-digest`, `output-comparison` and `operation-outputs`. Of these a client implements only `output-comparison`, over the digests DFO gives it.

An environment variable with an empty value counts as unset in every rule.

## Credentials path (`credentials-path`)

The credentials file is the first of:

1. `$DFO_CREDENTIALS_FILE`, as given;
1. on Linux and macOS, `$XDG_CONFIG_HOME/dfo/credentials.toml`, else `~/.config/dfo/credentials.toml`;
1. on Windows, `%APPDATA%\dfo\credentials.toml`, else `<home>\AppData\Roaming\dfo\credentials.toml`. Windows ignores `XDG_CONFIG_HOME`.

## Cache directory (`cache-dir`)

The cache root is the first of:

1. `DFO_CACHE_DIR`;
1. `BBLOCKS_CACHE_DIR`, shared with the bblocks packages;
1. the platform cache directory for `dfo`: on Linux `$XDG_CACHE_HOME/dfo`, else `~/.cache/dfo`; on macOS `~/Library/Caches/dfo`; on Windows `%LOCALAPPDATA%\dfo\Cache`, else `<home>\AppData\Local\dfo\Cache`.

A leading `~` in a variable expands to the home directory. Each client chooses the layout below the root.

## Credentials file (`credentials-file`)

The file is UTF-8 text in a subset of TOML. Lines split on `\n`, and a line drops a final `\r` and its surrounding spaces and tabs. A line is one of:

- empty, or a comment that starts with `#`;
- a table header `[name]`, which opens the profile `name`;
- an entry `name = "value"`, with spaces or tabs allowed around `=`, which sets `name` in the open profile.

A name is one or more of `A-Z`, `a-z`, `0-9`, `_` and `-`. A value has no `"`, no `\` and no control character. A profile keeps every entry, and a client reads `key`.

The first broken line refuses the file with its 1-based line number and a reason: `outside_table` for an entry before any header, `duplicate_table`, `duplicate_key` within a profile, and `invalid_line` for anything else, a trailing comment included. Only the Python CLI writes the file, readable by its owner only.

## Key lookup (`key-lookup`)

A client resolves its key when it is built, and again after a 401. The first source found wins:

1. the `api_key` argument: a key, or `false` to force anonymous use. An empty string raises `key_empty`. The argument may also be a callable or a key object, called or unwrapped when the key is resolved;
1. `DFO_API_KEY`;
1. the credentials file, profile `$DFO_PROFILE`, else `default`;
1. inside Colab, a notebook secret named `DFO_API_KEY`;
1. otherwise, anonymous.

The file is read only when no earlier source wins. A missing file or a missing `default` profile goes on to the next source. A file that does not parse raises `credentials_file_invalid`, a profile that `DFO_PROFILE` names and the file lacks raises `profile_not_found`, and a chosen profile without a `key`, or with an empty one, raises `profile_without_key`.

## Base URL (`base-url`)

A client resolves its base URL when it is built. The first source found wins, and only that source is checked:

1. the `base_url` argument of the call or constructor;
1. `DFO_BASE_URL`;
1. the public default, `https://developmentfinance.org/v2`.

It must be an absolute `http` or `https` URL with a host, and have none of these:

- userinfo, an empty one as in `https://@host/api` included;
- a query or a fragment;
- a `.` or `..` path segment, also with a dot written `%2e` or `%2E`;
- a backslash, or a character outside visible ASCII;
- a port that is not 1 to 65535 in decimal digits, an empty port after `:` included;
- an IPv4 host in any form but four decimal numbers, such as `127.1` or `0x7f.1`;
- a path that ends in `/api` or `/api/v1`, trailing slashes aside. The message names the `/v2` URL of the same host.

An invalid value raises `base_url_invalid`, and so does an empty argument. A relative URL is invalid, except in a TypeScript client inside a browser page, which resolves it against the page's address.

A valid value with no path gets `/v2`. Any other is used as given, less its trailing slashes. A key sent over plain `http` to a host that is not loopback is refused by `insecure_transport`, outside this rule.

## Timeout and retries (`timeout-and-retries`)

`timeout` is the seconds a whole call may take, and `max_retries` the retries a refused or failed request may spend. Each is the first of:

1. for `timeout` only, the call's argument;
1. the client's argument, `timeout` or `max_retries`;
1. `DFO_TIMEOUT` or `DFO_MAX_RETRIES`;
1. the default. `max_retries` is 2. For `timeout` each call has its default: `search` and `choose` stop after 60 seconds, and `fetch`, an answer's fetch and the analysis calls wait as long as the server takes.

- A client checks only the source it chose, when it is built. An invalid variable then raises, and goes unread under a client argument.
- A `timeout` of null at the call waits without a bound. At the client it sets no bound, so each call keeps its default whatever `DFO_TIMEOUT` is.
- `with_options`, `withOptions` in TypeScript, takes its arguments as the client's, keeps the parent's resolved value for any setting it leaves out, and reads no variable.
- A `timeout` is null or a finite number above 0. `DFO_TIMEOUT` matches `[0-9]+(\.[0-9]+)?` in ASCII, above 0.
- `max_retries` is an integer from 0 to 10. `DFO_MAX_RETRIES` matches `[0-9]+` in ASCII, within the same bounds.
- A boolean argument is refused. An invalid value raises `InvalidRequestError` `invalid_argument` before any request, and the message names the argument or variable.
- A TypeScript client takes its timeout arguments in milliseconds, and `Infinity` there sets no bound. `DFO_TIMEOUT` is in seconds in every client, and so are the vectors.

## Key format (`key-format`)

A secret key is `dfo_k_`, then a base62 body, then a 6-character checksum. `dfo_p_` marks a key that is safe in a browser. Base62 is `0-9A-Za-z` in that order. The checksum is the CRC32 (ISO-HDLC, as zlib computes it) of the body's ASCII bytes, in base62, left-padded with `0` to six characters. Issued keys have a 32-character body, and the check ignores length.

The check reports the first failure: `unknown_prefix`, `not_base62` for a character after the prefix, and `checksum_mismatch` when the body is empty or its checksum differs. **A failure only warns**, with the code `key_<reason>`, and the client sends the key anyway, so a change of key format forces no upgrade.

## Reading order (`reading-order`)

A client presents a dataset's columns and rows in reading order, in every table it returns. The order moves columns and rows and changes no value. A client hashes a downloaded file before it orders anything, so the digest and the ref keep the server's file.

**Slots.** `reading_columns` in `reading-order.json` lists nine slots. The first name of a slot that the dataset has fills the slot, and a slot with no name present stays empty. `financingExtender`, the IATI extending agency, takes the place of `financingProvider`.

| Slot        | Long layout                                               | Frame layout                                          |
| ----------- | --------------------------------------------------------- | ----------------------------------------------------- |
| Time period | `time_period`                                             | `time_period`                                         |
| Provider    | `financingProvider_label`, else `financingExtender_label` | `financingProvider`, else `financingExtender`         |
| Recipient   | `financingRecipient_label`                                | `financingRecipient`                                  |
| Subject     | `observationAbout_label`                                  | `observationAbout`                                    |
| Purpose     | `crsPurpose_label`                                        | `stat_var_crsPurpose`                                 |
| Value       | `value`                                                   | `value`                                               |
| Unit        | `unit_label`                                              | `unit`                                                |
| Flow type   | `crsTypeOfFlow_label`, else `dac2aAidType_label`          | `stat_var_crsTypeOfFlow`, else `stat_var_dac2aAidType` |
| Provenance  | `provenance_label`                                        | `provenance`                                          |

**Columns** come in four groups:

1. the filled slots, in slot order;
1. the other columns whose values differ between rows, in the server's order;
1. the other columns with one value in every row, null included, in the server's order;
1. `stat_var`, last whether or not it varies.

A table with no row or one row has no column that varies. Cells are equal as JSON values: `1` and `1.0` are one value, `true` and `1` are not, null equals null, and NaN equals NaN. Lists are equal item by item in order, and structs field by field in any order.

**Several members.** `part` comes first: the words of the question the row's member answers, joined by `; ` when it answers several parts. It is the member's sentence when the member answers none or another member would get the same words. The groups are judged over the stacked table, where a column that a member lacks is null.

**Rows** of each member are sorted by these keys, and the members follow one another in order:

1. the filled slots in slot order, without `value` and the time period;
1. the varying columns in presented order, then `stat_var` when it varies. A column of lists or structs is no sort key;
1. the time period, so that the years of each series read together.

Each key sorts ascending, numbers by value, strings by code point, nulls last. Rows that tie keep the server's order.

## Client identity (`client-identity`)

Every request to the API has `X-DFO-Client: <client>/<version> (<runtime>)`. `<client>` is `dfo-python` or `dfo-ts`, and `<version>` the package version as the package states it. `<runtime>` is:

- in Python, the name `platform.python_implementation()` gives and the major and minor version, such as `CPython 3.14`;
- in TypeScript, `Node`, `Deno` or `Bun` with the major and minor version, `browser` in a browser page or worker, and `other` in any other runtime, such as Cloudflare Workers.

`pattern` in `client-identity.json` matches every well-formed value.

- An API request is one to the base URL's origin. A request to any other origin, a signed storage URL included, has no `X-DFO-Client`.
- In a browser, the file request sent with `redirect: "follow"` has the API key alone, because the browser forwards every other header to the storage host.
- A caller cannot replace or remove the header. A client checks the `headers` argument before any request, and what a header provider returns each time it is called. A name equal to `X-DFO-Client` in any letter case raises `InvalidRequestError` `header_invalid`, whatever its value.
- Every other header is the caller's to set, `User-Agent` included. The default `User-Agent` is `dfo-python/<version>`, or `dfo-ts/<version>` outside a browser. A browser forbids setting it.

## Role keys (`role-keys`)

A caller narrows a spec by its entity roles with `entities=`. The keys are `place`, the place a measure is about, and the flow directions `origin` and `destination`. A client posts `place` as the wire role `observationAbout` and each direction as itself. `Spec.roles`, `specRoles(spec)` in TypeScript, and every error name the caller key. `observationAbout` is no caller key.

**The roles a spec takes** are those its `definition.identity` binds in `entities` or lists in `open_roles`, in that order, each with the dcids it is bound to or null. A spec that names one flow direction takes both, and the unnamed one comes last, since it reads as the total. A spec that names no role takes `{}`.

**Checks.** A client checks each key before any request. A key outside the spec's roles raises `InvalidRequestError` `invalid_argument`, and the message names the key and the spec's roles. For a spec that names no role, a client posts `place` as `observationAbout` and any other key as typed, and the server checks them. It still refuses `observationAbout`, naming `place`.

**Posting.** The server replaces the whole binding. So a client posts the spec's `identity.entities`, with each role the caller names replaced by its dcids and each role the caller sets to null dropped.

**Columns.** `columns` in `role-keys.json` maps the role column of a party-totals entry, such as `financingRecipient`, to its role key. A column it does not name, such as `observationAbout`, has none.

## Output digest (`output-digest`)

A derived member's `output_digest` names the output of its frame: the values, with the variable, members, period and unit of each, and nothing about how they were computed. DFO computes it when it stores the frame, and a client copies it.

The digest is `out_` and the first 32 lowercase hex characters of the SHA-256 of a document in UTF-8. The document is the RFC 8785 (JCS) serialisation of `{"digest_version": "out2", "columns": [...], "rows": [...]}`, over a frame as `contract/docs/frame-grammar-v1.md` defines it:

- `columns` lists `stat_var`, the frame's role columns in its order, `time_period`, `value` and `unit`.
- Each row has the frame row's cells in those columns, with `recipe` dropped from every unit-request object, in a `unit` cell and in either part of a composed unit. `deflation_basis` stays, since it is part of what the number means.
- The rows are sorted by the UTF-8 bytes of each row's JCS serialisation, and a repeated row stays.

`measurementMethod`, `provenance`, `status` and `recipe` are left out because they move when a source is imported again or a recipe is revised while no number moves.

**Computed variables.** `compare`, `sum_of`, `share_of` and `quotient_of` write rows under `dcid:` and the step's `ops_` id, which depends on the versions read and the engine. The document replaces that variable by a name built from what was computed: `mv_` and the first 32 hex digits of the SHA-256 of a name document. The name document is the JCS serialisation of an object with:

- `verb`, the step's verb;
- one member for each frame slot the step fills, keyed by the slot's name in the recipe tree (`frame_ref`, `right_frame_ref`, `denominator_frame_ref`), with the names of the variables of that slot's input, sorted by their UTF-8 bytes.

A root dataset has the `stat_var` values of its frame. `filter`, `aggregate`, `rank` and `growth` have their input's variables, `join` the union of its inputs', and a step that writes its variable has that variable's `mv_` name. For example, a `quotient_of` of ODA by population has the name document `{"denominator_frame_ref":["dcid:Count_Person"],"frame_ref":["dcid:Amount_ODA"],"verb":"quotient_of"}` and the name `mv_d355e59c50ff8cf07e86a4da12b64297`.

So equal computations share a digest across recipes, engine releases and upstream rebuilds that move no number, and a computation with its sides swapped has another. A `filter` that narrows a root of several variables leaves the name listing all of them, which errs towards two outputs differing.

## Output comparison (`output-comparison`)

- **`==`, `equals` in TypeScript**, says whether two refs name the same versions, recipes and renderings. They have as many members, and the members at each position have the same `spec_id`, `content_version`, `rendering` and, for a derived member, `recipe`. `party_totals: false` and `without_party_totals: true` are one cut. A rolling recipe and a fixed one therefore stay apart in a cache even when their rows match.
- **`same_data`, `sameData` in TypeScript**, says whether two refs have the same output. They have as many members, and at each position both are derived members with the same `output_digest`, or both are dataset members with the same `content_version` and the same party-totals cut. A dataset member and a derived member never have the same output. A dataset's layout and file format do not count.

Both ignore `format_version`, `parts`, `sentence`, artifact digests, roots, execution identities and resolved periods. A pipeline that rebuilds on `not same_data` then rebuilds only when an output moved.

## Operation outputs (`operation-outputs`)

| Operation  | Value                                                                                   | Unit                                                                       |
| ---------- | --------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `share_of` | 100 times the ratio                                                                     | `Percent`                                                                  |
| `compare`  | `data` minus `other`, for each pair and period both have                                | the one both share                                                         |
| `sum_of`   | `data` plus `other`, for each pair and period both have                                 | the one both share                                                         |
| `growth`   | relative: a fraction of the start value, 0.25 for 25 per cent. Absolute: the change     | relative: `RelativeChange`. Absolute: the input's                          |
| `join`     | the rows of both readings that `on` pairs, one row per side for each key and period     | each row keeps its unit                                                    |

- **`share_of`** with a second reading divides each row of `data` by the row of `other` that `on` pairs it with in the same period. With none, it divides each member of `by` by the total of every member in the period, after the member's rows add up.
- **`growth`** has one row for each member, with the window as its period, such as `2018/2022`. A member without a value at both ends has no row. A relative growth also leaves out a start or end value of zero or a change of sign (`zero_or_sign_crossing_base`), and both leave out a change that is not finite (`non_finite`). Two rows of one member in one period refuse with `role_ambiguous`.
- **Units do not mix.** `compare` and `sum_of` refuse two different units with `cross_frame_unit_mismatch`, so a growth rate does not meet a share, nor a difference in percentage points a level. `share_of` and `quotient_of` refuse a side whose selected rows are in `RelativeChange`, or that derives from a share or a relative growth, with `quotient_of_side_unit_unsupported`.
- **Names.** An output keeps `data`'s names for the roles `on` pairs. `share_of`, `compare` and `sum_of` write rows under a variable of their own, and `join` and `growth` keep their inputs' variables. A vector leaves `stat_var` out of a row that an operation writes under its variable, and lists output rows in any order.
