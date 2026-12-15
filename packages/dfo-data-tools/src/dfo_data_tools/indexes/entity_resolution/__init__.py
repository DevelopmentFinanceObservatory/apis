"""Resolve text to graph-confirmed entities for Search and the graph API.

Resolvekit candidates pass a listed-name gate and graph confirmation. Misses use description
arcs. Groups come from the membership registry, which confirms them and their members. A
`kinds` filter keeps the requested kinds. Results align with input texts, and callers choose
the role-admission policy. Surfaces share a reference-counted resolvekit resolver. The group
registry and membership policy live for the whole process."""
