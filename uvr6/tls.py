"""The certificates UVR trusts for its secure connections.

UVR downloads models, the model lists and the bulletin over HTTPS with urllib. Python on Windows checks a
server's certificate against the Windows certificate store only, and Windows adds a root certificate to that
store the first time its own programs need it. A server whose certificate chains to a newer root
(github.com with "Sectigo Public Server Authentication Root E46", for one) can be met before Windows has
fetched that root: every download from it and the start's online check then fail with
"certificate verify failed: unable to get issuer certificate", while a browser works.

Every connection therefore trusts the Windows store (a company proxy's or a security program's own root, which
some computers need) AND the Mozilla roots of the certifi package shipped with UVR. The check itself is
never turned off: a certificate neither store vouches for is still refused.
"""
from __future__ import annotations

import ssl
import threading

_lock = threading.Lock()
_context: ssl.SSLContext | None = None


def secure_context() -> ssl.SSLContext:
    """One verifying client context for the whole application: the system's roots plus certifi's."""
    global _context
    with _lock:
        if _context is None:
            context = ssl.create_default_context()
            try:
                import certifi

                context.load_verify_locations(cafile=certifi.where())
            except Exception:  # noqa: BLE001 (no certifi: the system's roots alone, as before)
                pass
            _context = context
        return _context


def _default_https_context(*args, **kwargs) -> ssl.SSLContext:
    if args or kwargs:      # a caller that asks for something particular gets Python's own
        return ssl.create_default_context(*args, **kwargs)
    return secure_context()


def install() -> None:
    """Make urllib's and http.client's HTTPS connections use ``secure_context`` when no context is given."""
    ssl._create_default_https_context = _default_https_context


__all__ = ["secure_context", "install"]
