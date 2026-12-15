"""Synchronous, HTTP-free registry for canonical spec definitions.
It recomputes identities, stores definitions transactionally, and quarantines collisions.
Callers crossing an async boundary run registry calls in a worker thread.
"""
