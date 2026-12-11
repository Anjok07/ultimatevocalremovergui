"""One application wide event filter for all of UVR's own.

Many modules need a filter on the application (the fades, the edges, the menus, the hints, the
window frames). Qt calls every installed filter for every event of every object, and each call
crosses from Qt into Python and builds the event's type again, a cost paid per filter and per
event by filters that look at a handful of event types each and return at once for the rest.

Here a module says which event types it wants, and one filter reads the type of an event once and
hands the event only to the modules that asked for it:

    from uvr6.ui import event_hub
    event_hub.install(my_filter, (QEvent.Show, QEvent.Hide))

``my_filter`` is an ordinary QObject and its ``eventFilter(obj, event)`` is called as Qt would call it,
for those types only. It keeps its own check of the type, so it also works when installed
directly. As with Qt, the filter installed last is asked first, and one that returns True
ends the event for the others and for the object.

``lift`` and ``restore`` take a filter out for a while (the theme's restyle, where thousands of
style events are no one's business) and put it back. ``remove`` forgets it.

UVR6_EVENT_HUB=off installs every filter directly on the application.
"""
from __future__ import annotations

import os
import sys

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication


def enabled() -> bool:
    return os.environ.get("UVR6_EVENT_HUB", "").strip().lower() != "off"


class _Hub(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.members: list = []         # (filter, frozenset of event types), in the order installed
        self.lifted: set = set()        # ids of the filters taken out for a while
        self.by_kind: dict = {}         # event type -> tuple of filters, the one installed last first

    def rebuild(self) -> None:
        table: dict = {}
        for member, kinds in reversed(self.members):
            if id(member) in self.lifted:
                continue
            for kind in kinds:
                table.setdefault(kind, []).append(member)
        self.by_kind = {kind: tuple(found) for kind, found in table.items()}

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        found = self.by_kind.get(event.type())
        if found is None:
            return False
        for member in found:
            try:
                if member.eventFilter(obj, event):
                    return True
            except Exception:  # noqa: BLE001
                # as when Qt calls a filter itself: the error is reported and the others still see the event
                sys.excepthook(*sys.exc_info())
        return False

    def index_of(self, member) -> int:
        for i, (found, _kinds) in enumerate(self.members):
            if found is member:
                return i
        return -1

    def forget(self, member) -> None:
        i = self.index_of(member)
        if i >= 0:
            del self.members[i]
            self.lifted.discard(id(member))
            self.rebuild()


_hub: "_Hub | None" = None
_direct: list = []      # the filters installed straight on the application (the hub is off)


def hub() -> "_Hub | None":
    return _hub


def install(member: QObject, kinds, app: "QApplication | None" = None) -> None:
    """``member.eventFilter`` is called for every event whose type is in ``kinds``, of any object of
    the application. Installing it again moves it to the front (asked first) with the new types."""
    global _hub
    app = app or QApplication.instance()
    if app is None or member is None:
        return
    kinds = frozenset(kinds)
    if not enabled():
        app.installEventFilter(member)
        if not any(found is member for found in _direct):
            _direct.append(member)
        return
    if _hub is None:
        _hub = _Hub(app)
        app.installEventFilter(_hub)
    i = _hub.index_of(member)
    if i >= 0:
        del _hub.members[i]
    _hub.members.append((member, kinds))
    _hub.rebuild()


def is_member(member) -> bool:
    return _hub is not None and _hub.index_of(member) >= 0


def lift(member, app: "QApplication | None" = None) -> None:
    """Take ``member`` out for a while (``restore`` puts it back). One that was installed straight
    on the application is removed from it."""
    if is_member(member):
        _hub.lifted.add(id(member))
        _hub.rebuild()
        return
    app = app or QApplication.instance()
    if app is not None:
        app.removeEventFilter(member)


def restore(member, app: "QApplication | None" = None) -> None:
    if is_member(member):
        _hub.lifted.discard(id(member))
        _hub.rebuild()
        return
    app = app or QApplication.instance()
    if app is not None:
        app.installEventFilter(member)


def remove(member, app: "QApplication | None" = None) -> None:
    if is_member(member):
        _hub.forget(member)
        return
    app = app or QApplication.instance()
    if app is not None:
        app.removeEventFilter(member)
    for i, found in enumerate(_direct):
        if found is member:
            del _direct[i]
            break


__all__ = ["enabled", "install", "lift", "restore", "remove", "is_member", "hub"]
