"""Network packs: a new network for UVR6 without a new installer.

A pack is one signed ``.uvrpack`` file in the user data folder. It holds a small Python module
with a network and its ``ModelVariant`` declaration, and a manifest that describes it. UVR6 loads
a pack only after every check passed, and it checks again on every load:

    ed25519.py    the signature check, in plain Python (RFC 8032)
    keys.py       the public keys UVR6 trusts, by role (empty until the keys are made), and what was revoked
    trust.py      the keys in effect: the built in ones and the signed key change file
    manifest.py   the manifest, its canonical form, and the refusals with their plain reasons
    scan.py       the code check: what a pack may import and touch
    loader.py     the order of the checks, the load from memory, the registration as a variant
    builder.py    how a pack file is written (for the offline signing tool)

Nothing here runs at start. ``uvr6.archs.variants.load_pack`` asks the loader when a model names
a network that no built in module has.
"""
