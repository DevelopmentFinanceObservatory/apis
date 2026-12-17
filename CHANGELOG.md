# Changelog

## Unreleased

### Behaviour changes

- Search API: a parsed part that omits `quantity` reads its measure as a plain amount or count. The engine reads no share, rate or per-person form from `variable_text`, so a client asking for "debt to GDP" or "aid per person" posts that form in `ParsedPart.quantity`. The raw_text door posts the form the reader reads from the query.
