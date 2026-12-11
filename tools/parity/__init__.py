"""Reference parity: UVR6 against the original implementations of the models it runs.

A parity case names a real model file (by SHA-256), its config, the reference implementation
(repository URL and exact revision, the entry point and its settings), the input fixture and the
UVR6 settings that are equivalent. ``run_parity`` runs the reference entry point in its own
interpreter, runs UVR6 on the same input, compares the decoded stems sample by sample and writes
a JSON record with every hash, command, metric and the verdict.

The weights, the reference checkouts and the fixtures live outside the tree (``UVR_PARITY_CACHE``,
see ``tools/parity/harness.py``).

Verification statuses:

* REFERENCE PARITY: the original referenced implementation was run and UVR6's output matches it.
* PUBLISHED OUTPUT PARITY: the original runner cannot be executed, UVR6 matches an output the
  author published.
* FUNCTIONAL VERIFIED: the real model runs correctly in UVR6, the original has not been compared.
* BLOCKED / UNVERIFIED: parity cannot currently be established.
"""
from __future__ import annotations

REFERENCE_PARITY = "REFERENCE PARITY"
PUBLISHED_OUTPUT_PARITY = "PUBLISHED OUTPUT PARITY"
FUNCTIONAL_VERIFIED = "FUNCTIONAL VERIFIED"
BLOCKED = "BLOCKED / UNVERIFIED"
STATUSES = (REFERENCE_PARITY, PUBLISHED_OUTPUT_PARITY, FUNCTIONAL_VERIFIED, BLOCKED)
