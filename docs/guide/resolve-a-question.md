---
description: Turn a plain-English question into a dataset, and choose between its readings.
---

# How to resolve a question

`POST /v2/search/resolve` reads a question and names the dataset that answers it. [How to get a dataset](get-a-dataset.md) then covers the download.

You need `curl` and `jq`, and the address of the API.

```bash
export DFO_API=https://developmentfinance.org
```

## Ask a question

A question can have up to 2,000 characters.

```bash
curl -fsS "$DFO_API/v2/search/resolve" \
  -H "Content-Type: application/json" \
  -d '{"question": "ODA disbursements from Germany to Nigeria for basic health care"}' \
  > health.json

jq '.parts[] | {status, sentence, dataset: .dataset.id, coverage: (.coverage | {from, to, series, rows})}' health.json
```

```json
{
  "status": "definite",
  "sentence": "Germany's gross ODA disbursements to Nigeria for basic health care, 1995 to 2025. Current US dollars · OECD Creditor Reporting System (CRS).",
  "dataset": "spec_cbbf3182f63b82514876a277dd850bad",
  "coverage": {
    "from": 1995,
    "to": 2025,
    "series": 5,
    "rows": 32
  }
}
```

An answer has one part for each measure the question names, up to six. "GDP and population of Kenya since 2015" has two parts, and each has a dataset.

## Read the status

Each part has a `status`, and the answer has one for all its parts. All of them arrive with HTTP `200`.

| Status | Meaning | What to do |
| --- | --- | --- |
| `definite` | One reading was chosen. | Check `sentence`, then use `dataset.id`. |
| `candidates` | The question has several readings. | Choose one from `candidates`. |
| `no_data` | No data match the reading. | Read `refusal` and `departures`, which say why. |
| `unsupported` | The API can't answer this part. | Read `refusal`. |

Two more apply to the whole answer. `mixed` means that its parts differ in status. `declined` means that the question asks for something other than data, and `refusal` says what.

A definite part can also have these members.

- `assumptions` are choices the API made because the question left them open.
- `departures` are places where the reading differs from the question, such as a year with no data.
- `warnings` are cautions about the data. Each has a `code`, a `severity`, and usually a `detail` to read.

## Choose between candidates

A name can have several meanings. This question doesn't say which Congo.

```bash
curl -fsS "$DFO_API/v2/search/resolve" \
  -H "Content-Type: application/json" \
  -d '{"question": "Aid to Congo in 2022"}' \
  > congo.json

jq '.parts[0] | {status, sentence, candidates: [.candidates[] | {reason, dataset: .dataset.id, sentence}]}' congo.json
```

```json
{
  "status": "candidates",
  "sentence": "\"Congo\" matches more than one entity: \"Congo [DRC]\" and \"Congo [Republic]\".",
  "candidates": [
    {
      "reason": "name_ambiguous",
      "dataset": "spec_fe38419c3f3c3fbd2678ec6bc280a5f4",
      "sentence": "Net disbursements (bilateral flows) to Democratic Republic of the Congo from official donors (DAC) for official development assistance in 2022. Current US dollars · OECD DAC2a."
    },
    {
      "reason": "name_ambiguous",
      "dataset": "spec_d9e519a0dc9d0f174d9da13511795fb8",
      "sentence": "Net disbursements (bilateral flows) to Republic of the Congo from official donors (DAC) for official development assistance in 2022. Current US dollars · OECD DAC2a."
    }
  ]
}
```

Each candidate is a dataset you can use at once, with no second question.

## Switch to another reading

A part lists in `alternatives` what else it could serve. This prints the other measures of the health question.

```bash
jq -c '.parts[0].alternatives[] | select(.axis == "measure_basis") | {label, active, available}' health.json
```

```json
{"label":"gross disbursements, current USD","active":true,"available":true}
{"label":"net disbursements, current USD","active":false,"available":true}
{"label":"grant equivalents, current USD","active":false,"available":true}
{"label":"commitments, current USD","active":false,"available":true}
```

An available alternative that isn't active has either a `dataset`, which you can use as it is, or an `edit`. Post the `edit` to `/v2/datasets` to get its dataset.

```bash
jq '.parts[0].alternatives[] | select(.id == "measure_basis:commitments") | .edit' health.json \
  | curl -fsS "$DFO_API/v2/datasets" -H "Content-Type: application/json" -d @- \
  | jq '{id, latest_version}'
```

```json
{
  "id": "spec_d5023b6abf0cc3759acc5248998c4ddb",
  "latest_version": null
}
```

To read the sentence of any dataset, send its id as `base`.

```bash
curl -fsS "$DFO_API/v2/search/resolve" \
  -H "Content-Type: application/json" \
  -d '{"base": "spec_d5023b6abf0cc3759acc5248998c4ddb"}' \
  | jq -r '.sentence'
```

```text
Germany's ODA commitments to Nigeria for basic health care, 1993 to 2025. Current US dollars · OECD Creditor Reporting System (CRS).
```

## Send the pieces yourself

If your program already knows the measure, the parties, and the years, send them as `parts`. A `node` fixes a party to one graph id, so no name is guessed. [How to look up names and codes](look-things-up.md) shows how to find one.

```bash
curl -fsS "$DFO_API/v2/search/resolve" \
  -H "Content-Type: application/json" \
  -d '{
    "parts": [{
      "text": "ODA disbursements",
      "entities": [
        {"text": "Germany", "role": "provider"},
        {"text": "Congo", "node": "country/COD", "role": "recipient"}
      ],
      "time": "2015 to 2022",
      "unit": "constant 2022 US dollars"
    }]
  }' \
  | jq '.parts[0] | {status, sentence, dataset: .dataset.id}'
```

```json
{
  "status": "definite",
  "sentence": "Germany's net disbursements (bilateral flows) to Democratic Republic of the Congo for official development assistance, 2015 to 2022. Constant 2022 US dollars, donor prices · OECD DAC2a.",
  "dataset": "spec_2d96a2d772d2d0405d3d03a466d65b22"
}
```

`text` is the measure alone. `role` is `provider`, `recipient`, or `place`, and for debt also `creditor` or `debtor`. To get a `series` for every member of a role, name the role in `open_roles` and leave it out of `entities`.

## Stream the answer

Send `Accept: text/event-stream` to receive each part as soon as it is ready.

```bash
curl -fsSN "$DFO_API/v2/search/resolve" \
  -H "Accept: text/event-stream" \
  -H "Content-Type: application/json" \
  -d '{"question": "ODA from Germany to Kenya in 2022"}' \
  | grep '^event:'
```

```text
event: accepted
event: interpretation
event: part
event: result
```

The `result` event has the whole answer, the same body as a request without the header. A failure after the stream has started arrives as an `error` event with the problem.

## Troubleshooting

- The place is wrong or ambiguous. Look the name up, then send its id as a `node`.
- The answer is `no_data` for a year. `departures` gives the years the data cover.
- The question asks for a ranking, a share, or growth. Search returns the amounts behind it and lists the calculation in `steps`. [How to get a dataset](get-a-dataset.md#calculate-from-a-dataset) shows how to run it.
- The response is not `200`. [API conventions](conventions.md#errors) explains the problem body.

## Next

[How to get a dataset](get-a-dataset.md) turns the dataset id into a file.
