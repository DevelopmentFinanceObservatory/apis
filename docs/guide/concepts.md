---
description: Understand how questions, datasets, versions, indicators, and rows fit together.
---

# How the API fits together

The API answers a question in two steps. Search reads the question and names a dataset. A version request then builds the data of that dataset, or returns the data already stored.

## Check the reading first

Every answer states in a sentence what the question was read as. For "ODA disbursements from Germany to Nigeria for basic health care" it is this one.

```text
Germany's gross ODA disbursements to Nigeria for basic health care, 1995 to 2025. Current US dollars · OECD Creditor Reporting System (CRS).
```

The sentence shows choices the question left open. Here they are gross disbursements, every year with data, current prices, and the source. `definite` means that Search settled on one reading, which can differ from the one you meant. The answer's `alternatives` list what else you could have, such as net disbursements or constant prices.

## Datasets and versions

A dataset is a definition: a measure, the parties or places it is about, the years, the unit, and the source. Its id starts with `spec_` and is derived from the definition, so the same definition always has the same id. Any change to the definition gives another dataset.

A version is the data of a dataset as built at one time. Its id starts with `cv_` and identifies its exact contents. When the source publishes new data, the dataset gets a new version when it is next built, and the earlier one keeps its numbers. When nothing has changed, a rebuild returns the version you already have.

Store the dataset id to follow a number as it is updated. Store the version id to return to the exact numbers you used. The `cite_as` link of a version is the one to publish.

## Indicators and rows

An indicator is a measure with every dimension fixed, such as gross disbursements for basic health care given as standard grants for project-type interventions. The API calls it a `stat_var`. A question that leaves a dimension open covers several indicators. The question above names no type of cooperation, so its dataset has five indicators.

A `series` is one indicator for one provider and recipient, or for one place, over time. A row is one `series` in one year, or in one month or quarter where the source publishes those. The dataset above has 5 `series` and 32 rows.

## Before you add rows together

Rows in one file can overlap. A dataset with no recipient named can include the total of a group beside the members of that group, and a code can include the codes below it. A sum over such rows counts the same money twice.

Two parts of the API help. The answer's `open_axes` lists the dimensions that vary, and `summable` says whether its values add up to a complete total. A calculated dataset does the sum for you, and its build fails when a step is certain to count the same amounts twice. [How to get a dataset](get-a-dataset.md#calculate-from-a-dataset) shows one.

## Sources and units

Two sources can publish different numbers for the same measure. The sentence names the source the dataset reads, and the version repeats it in `citation` with its licence. The `alternatives` of an answer list the other sources, and those with `available` set to `true` can serve the question.

Money comes in the currency and prices the source publishes, unless the question or an edit asks for another unit. The API converts a dataset to another currency, at current or constant prices, for the years its exchange rates and deflators cover.

## Next

[How to resolve a question](resolve-a-question.md) shows how to read an answer and choose another reading. [How to get a dataset](get-a-dataset.md) shows how to build, download, and edit a dataset.
