"""The banner's lines drawn by the graphics card.

The QWidget banner is painted on the GUI thread, and a separation holds Python's lock for long stretches, so its
frames wait for the lock and the lines stutter while the application is busy. The same lines drawn by a Qt Quick
ShaderEffect, whose clock is a UniformAnimator on the threaded render loop, stay smooth under a job at no cost
to it: nothing of the motion needs Python or the GUI thread.

How it fits in the banner (BannerWidget is what shows where this cannot run):

- A QQuickView in a window container covers the banner. It is transparent for the pointer (the banner beneath
  gets every move, press and the cursor, the theme switch included) and never takes the focus.
- Three layers in the order of BannerWidget.paintEvent: a picture of the field and the dots, the lines (the
  shader banner_lines.frag), a picture of the light masthead's foot, the logo and the sun and moon switch. The
  two pictures are painted by the banner's own code when something about them changes (a theme, a size, the
  switch under the pointer), never while the lines move.
- The lines' speed eases between standing still and full speed from an anchor the banner sets (clock_at, the
  same sum in the shader), so they stop and start where they are, with no Python per frame. The
  height of the swing under a job eases the same way (rise_at).
- A theme change lays a picture of the old look over the new one and fades it out with the window's own fade.
- When the lines stand still for good (Animate Banner off, Reduce motion, another application in front), the
  view stops drawing: a picture of its last frame shows in the banner beneath, the same pixels, and nothing is
  drawn until something moves or changes again (issue 2486: drawn at the screen's rate for ever, the clock's
  animator kept an idle laptop's graphics card busy).
- Loaded behind the splash (BannerWidget.attach_gpu, from MainWindow.prepare_settings_guide's place in app.py):
  the QML, the shader and Qt Quick's libraries load there, and a failure leaves the QWidget banner in place.

Off on the offscreen platform, with UVR6_BANNER_GPU=0, when Qt Quick cannot load, and when the scene
graph reports an error (the QWidget banner takes over where it stands).

Which adapter draws them (display_adapter): on a computer with a built-in chip that drives the screen and an
NVIDIA card beside it, Direct3D's first adapter is the NVIDIA card. A drawing surface on that card makes its
driver hold the whole card at a low power level, and a separation running beside the open window can take
twice as long. Drawn on the built-in chip the lines cost the card nothing. So on a
notebook with an NVIDIA card and a built-in Intel or AMD chip the lines go to the chip. A desktop keeps Qt's
choice (no slowdown there), unless its built-in chip drives a screen and its NVIDIA card drives none.

The render thread's clock on macOS (MAC_CLOCK, 14 December 2026, nothing of it runs on Windows): the lines ease
from an anchor given in the render thread's time, which Python only maps from the computer's time. Qt's default
animation driver counts one screen interval for each frame drawn, so on a Mac that clock ran fast or slow
whenever frames did not come at the rate Qt assumed (67 times too fast while the display slept, measured in
the built app). The lines then waited for a clock that was elsewhere and stood still with everything saying
they move, some of the time for half an hour. So on macOS the clock follows the computer's time
(ELAPSED_DRIVER), and it starts again at zero each time the lines are to move from standing still
(GpuLayer._restart_clock), so nothing depends on what it did while they stood. A restart reaches the render
thread a frame or two after it is asked for, and until then the old run still writes its reading. So for a
moment after it (CLOCK_SETTLE_S) the lines are given as standing where they are, whatever the clock reads, and
only then eased into motion: otherwise a frame could show them somewhere else (measured in the built app).

Qt's other animations on macOS (keep_animations_stepping, 14 December 2026, nothing of it runs on Windows): with
that driver Qt steps every animation of the application (a list's fade, a new window's fade, the drawers) only
when the Qt Quick view draws a frame, and asks no timer when the view draws none. The view draws none while the
lines stand still (Animate Banner off, another application in front), while the main window is covered or
minimized, and once the layer has let go. A list then stayed at the opacity 0 it is shown at (measured in the
built app: the border showed, and nothing in it). So on
macOS a plain timer gives Qt's animations their steps as well, the same call the view makes for each frame. The
time itself still comes from the driver, the computer's time, so a step more changes no animation's length.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QSize, Qt, QTimer, QUrl, Slot
from PySide6.QtGui import QColor, QGuiApplication, QImage
from PySide6.QtWidgets import QWidget

log = logging.getLogger(__name__)

PERIOD = 3600.0             # the render thread's clock runs 0 to PERIOD seconds, then again (banner.qml)
REANCHOR_S = 600.0          # at a steady speed the anchor moves on this often, so it never nears half a period
REST_AFTER_S = 1.0          # the lines stood still this long: the view stops drawing (GpuLayer._try_rest)
QML_DIR = Path(__file__).resolve().parent.parent / "resources" / "banner"
QML_FILE = QML_DIR / "banner.qml"
PROVIDER = "uvrbanner"
SWITCH = "UVR6_BANNER_GPU"
ADAPTER_SWITCH = "QT_D3D_ADAPTER_INDEX"     # Qt's own: which Direct3D adapter the scene graph draws on
ELAPSED_DRIVER = "QSG_USE_SIMPLE_ANIMATION_DRIVER"     # Qt's own: animations follow the computer's time
MAC_CLOCK = sys.platform == "darwin"        # the render thread's clock is kept as the module's text says
CLOCK_SETTLE_S = 0.06       # macOS: how long the lines are given as standing after the clock started again
STEP_MS = 16                # macOS: Qt's animations get a step this often from a plain timer (keep_animations_stepping)
STEP_AWAY_MS = 33           # ... and this often while another application is in front: fewer, and still well inside
                            # the 50 ms after which the fades call a frame late (state_fade.FRAME_BUDGET_MS)
NVIDIA = 0x10DE
BUILT_IN = (0x8086, 0x1002)                 # Intel and AMD: the makers of built-in chips
MICROSOFT = 0x1414                          # the Basic Render Driver (software)
SOFTWARE_FLAG = 2                           # DXGI_ADAPTER_FLAG_SOFTWARE


def clock_at(d: float, c0: float, v0: float, v1: float, ease: float) -> float:
    """The lines' clock ``d`` seconds after an anchor where it read ``c0`` at speed ``v0``, easing to speed ``v1``
    over ``ease`` seconds on a smoothstep. Before the anchor (``d`` < 0) the old speed goes on, so an anchor the
    render thread meets a little early or late changes nothing that shows. The shader computes the same."""
    e = max(float(ease), 1e-4)
    if d <= 0.0:
        return c0 + v0 * d
    if d < e:
        u = d / e
        return c0 + v0 * d + (v1 - v0) * e * (u ** 3 - 0.5 * u ** 4)
    return c0 + v0 * d + (v1 - v0) * (0.5 * e + (d - e))


def speed_at(d: float, v0: float, v1: float, ease: float) -> float:
    """The speed at ``d`` seconds after the anchor (the derivative of clock_at)."""
    if d <= 0.0:
        return v0
    e = max(float(ease), 1e-4)
    if d >= e:
        return v1
    u = d / e
    return v0 + (v1 - v0) * u * u * (3.0 - 2.0 * u)


def rise_at(d: float, r0: float, r1: float, ease: float) -> float:
    """The height of the swing ``d`` seconds after its anchor (a smoothstep from ``r0`` to ``r1``)."""
    u = min(1.0, max(0.0, d / max(float(ease), 1e-4)))
    return r0 + (r1 - r0) * u * u * (3.0 - 2.0 * u)


def choose_adapter(adapters: list, notebook: bool = False) -> "int | None":
    """Which Direct3D adapter the lines are drawn on, from ``adapters`` in Qt's order (list_adapters), each a
    tuple of (vendor id, is software, drives a screen). None leaves Qt's choice, the first adapter. An adapter
    is named only when the first one is an NVIDIA card and an Intel or AMD chip sits beside it. On a
    ``notebook`` that chip is taken whatever the screen flags say: with switchable graphics Windows reports
    the screen on the adapter the application prefers, so inside the application the flags name the NVIDIA
    card. On a desktop the chip is taken only when it drives a screen and the NVIDIA card drives none.
    Virtual and USB display adapters are never chosen. Everything else stays as it is."""
    real = [(i, vendor, screen) for i, (vendor, software, screen) in enumerate(adapters)
            if not software and vendor != MICROSOFT]
    if len(real) < 2 or real[0][0] != 0 or real[0][1] != NVIDIA:
        return None
    for i, vendor, screen in real[1:]:
        if vendor in BUILT_IN and (notebook or (screen and not real[0][2])):
            return i
    return None


def is_notebook() -> bool:
    """Whether the computer has a battery of its own. False when that cannot be asked."""
    if os.name != "nt":
        return False
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

        status = Status()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return False
        return status.BatteryFlag != 255 and not status.BatteryFlag & 128     # 128: no battery, 255: unknown
    except Exception:
        return False


def list_adapters() -> list:
    """The Direct3D adapters as (vendor id, is software, drives a screen), in the order Qt counts them for
    QT_D3D_ADAPTER_INDEX: the high performance order of IDXGIFactory6 (on a notebook the NVIDIA card first,
    where plain EnumAdapters1 lists the built-in chip first), and EnumAdapters1 where that interface is
    missing. Empty when they cannot be listed (not Windows, or any failure): the caller then changes nothing."""
    if os.name != "nt":
        return []
    try:
        import ctypes
        from ctypes import wintypes

        class Guid(ctypes.Structure):
            _fields_ = [("a", ctypes.c_ulong), ("b", ctypes.c_ushort), ("c", ctypes.c_ushort),
                        ("d", ctypes.c_ubyte * 8)]

        class Desc1(ctypes.Structure):
            _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint),
                        ("DeviceId", ctypes.c_uint), ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint),
                        ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                        ("SharedSystemMemory", ctypes.c_size_t), ("LuidLow", wintypes.DWORD),
                        ("LuidHigh", ctypes.c_long), ("Flags", ctypes.c_uint)]

        def method(pointer, index, *argtypes):
            table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(table[index])

        def release(pointer):
            if pointer:
                method(pointer, 2)(pointer)

        def guid(a, b, c, *d):
            return Guid(a, b, c, (ctypes.c_ubyte * 8)(*d))

        # IID_IDXGIFactory6 {c1b6694f-ff09-44a9-b03c-77900a0a1d17}
        iid6 = guid(0xC1B6694F, 0xFF09, 0x44A9, 0xB0, 0x3C, 0x77, 0x90, 0x0A, 0x0A, 0x1D, 0x17)
        # IID_IDXGIFactory1 {770aae78-f26f-4dba-a829-253c83d1b387}
        iid1 = guid(0x770AAE78, 0xF26F, 0x4DBA, 0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87)
        # IID_IDXGIAdapter1 {29038f61-3839-4626-91fd-086879011a05}
        iid_adapter = guid(0x29038F61, 0x3839, 0x4626, 0x91, 0xFD, 0x08, 0x68, 0x79, 0x01, 0x1A, 0x05)
        dxgi = ctypes.WinDLL("dxgi")
        create = dxgi.CreateDXGIFactory1
        create.restype = ctypes.c_long
        create.argtypes = [ctypes.POINTER(Guid), ctypes.POINTER(ctypes.c_void_p)]
        factory = ctypes.c_void_p()
        by_preference = create(ctypes.byref(iid6), ctypes.byref(factory)) == 0 and bool(factory)
        if not by_preference:
            factory = ctypes.c_void_p()
            if create(ctypes.byref(iid1), ctypes.byref(factory)) != 0 or not factory:
                return []

        def adapter_at(index, adapter):
            if by_preference:
                # IDXGIFactory6::EnumAdapterByGpuPreference is slot 29, 2 is DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE
                return method(factory, 29, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(Guid),
                              ctypes.POINTER(ctypes.c_void_p))(
                    factory, index, 2, ctypes.byref(iid_adapter), ctypes.byref(adapter))
            # IDXGIFactory1::EnumAdapters1 is slot 12
            return method(factory, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(
                factory, index, ctypes.byref(adapter))

        found = []
        try:
            for index in range(16):
                adapter = ctypes.c_void_p()
                if adapter_at(index, adapter) != 0 or not adapter:
                    break
                try:
                    desc = Desc1()
                    # IDXGIAdapter1::GetDesc1 is slot 10
                    if method(adapter, 10, ctypes.POINTER(Desc1))(adapter, ctypes.byref(desc)) != 0:
                        return []
                    output = ctypes.c_void_p()
                    # IDXGIAdapter::EnumOutputs is slot 7: its first output says whether it drives a screen
                    screen = method(adapter, 7, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(
                        adapter, 0, ctypes.byref(output)) == 0 and bool(output)
                    release(output)
                    found.append((int(desc.VendorId), bool(desc.Flags & SOFTWARE_FLAG), screen))
                finally:
                    release(adapter)
        finally:
            release(factory)
        return found
    except Exception:
        log.debug("the graphics adapters could not be listed", exc_info=True)
        return []


def display_adapter() -> "int | None":
    """Name the adapter the lines are drawn on to Qt, before its scene graph starts (see the module's text).
    A value somebody set already is left alone. The adapter's number, or None when nothing was named."""
    if os.environ.get(ADAPTER_SWITCH, "").strip():
        return None
    index = choose_adapter(list_adapters(), is_notebook())
    if index is not None:
        os.environ[ADAPTER_SWITCH] = str(index)
        log.info("the banner's lines are drawn on graphics adapter %d, the built-in graphics chip", index)
    return index


def wanted() -> bool:
    """Whether the graphics card banner may be tried at all: not on the offscreen or minimal platforms (a
    headless run), not when UVR6_BANNER_GPU is 0."""
    if os.environ.get(SWITCH, "").strip().lower() in ("0", "off", "no", "false"):
        return False
    app = QGuiApplication.instance()
    if app is None:
        return False
    return app.platformName() not in ("offscreen", "minimal", "")


class _Pictures:
    """The two pictures (and the theme change's cover) handed to Qt Quick by name."""

    def __init__(self) -> None:
        self.images: dict[str, QImage] = {}

    def provider(self):
        from PySide6.QtQuick import QQuickImageProvider

        pictures = self

        class Provider(QQuickImageProvider):
            def __init__(self) -> None:
                super().__init__(QQuickImageProvider.ImageType.Image)

            def requestImage(self, ident: str, size: QSize, requested: QSize) -> QImage:  # noqa: N802
                image = pictures.images.get(ident.split("?", 1)[0])
                if image is None or image.isNull():
                    image = QImage(1, 1, QImage.Format_ARGB32_Premultiplied)
                    image.fill(Qt.transparent)
                return image

        return Provider()


class _FirstFrame(QObject):
    """When the first frame after the clock started reached the screen: the render thread's time is about zero
    then (a queued signal, so no Python runs on the render thread)."""

    def __init__(self, owner: "GpuLayer") -> None:
        super().__init__()
        self._owner = owner

    @Slot()
    def hit(self) -> None:
        self._owner._first_frame()


# --- macOS: Qt's animations keep their steps whatever the view draws --------------------------------------------
_steps = None       # (the timer, the driver's memory, its step), made once. False: it could not be made


def _qt_core():
    """The QtCore library this process runs, opened by the very path it was loaded from (never a second copy)."""
    import ctypes

    system = ctypes.CDLL(None)
    system._dyld_image_count.restype = ctypes.c_uint32
    system._dyld_get_image_name.restype = ctypes.c_char_p
    system._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    for index in range(system._dyld_image_count()):
        name = system._dyld_get_image_name(index)
        if name and name.rsplit(b"/", 1)[-1] in (b"QtCore", b"libQt6Core.6.dylib"):
            return ctypes.CDLL(name.decode())
    return None


def keep_animations_stepping() -> bool:
    """macOS only (MAC_CLOCK). A plain timer steps Qt's animations, as the module's text says. PySide6 has no
    name for Qt's animation driver, so the two calls are made on QtCore itself: a driver of our own is made
    (never installed, it only lends its ``advance``), and the timer calls that. True when the timer runs.
    False (nothing made, nothing changed) where the library or one of the two names is not found: the caller
    then leaves Qt's default driver in place, which needs none of this."""
    global _steps
    if _steps is not None:
        return bool(_steps)
    _steps = False
    app = QGuiApplication.instance()
    if not MAC_CLOCK or app is None:
        return False
    try:
        import ctypes

        core = _qt_core()
        if core is None:
            return False
        make = core._ZN16QAnimationDriverC1EP7QObject       # QAnimationDriver::QAnimationDriver(QObject *)
        make.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        make.restype = None
        advance = core._ZN16QAnimationDriver7advanceEv      # QAnimationDriver::advance()
        advance.argtypes = [ctypes.c_void_p]
        advance.restype = None
        room = ctypes.create_string_buffer(256)             # a QObject is two pointers: room to spare, kept for good
        make(room, None)
        timer = QTimer(app)
        timer.setTimerType(Qt.TimerType.PreciseTimer)
        timer.setInterval(STEP_MS)

        def step() -> None:
            advance(room)

        def paced(state=None) -> None:
            # another application in front: the steps come more slowly, and no fade takes one for a late frame
            active = app.applicationState() == Qt.ApplicationState.ApplicationActive
            timer.setInterval(STEP_MS if active else STEP_AWAY_MS)

        timer.timeout.connect(step)
        app.applicationStateChanged.connect(paced)
        paced()
        timer.start()
        _steps = (timer, room, step, paced)
    except Exception as e:  # noqa: BLE001 (Qt's default driver stays: the lists fade, the lines are as before)
        log.info("Qt's animations are not stepped by a timer here (%s: %s)", type(e).__name__, e)
        _steps = False
    return bool(_steps)


class GpuLayer(QObject):
    """The Qt Quick layer of one BannerWidget. ``load`` returns False when it cannot run (the banner then stays
    as it was)."""

    def __init__(self, banner) -> None:
        super().__init__(banner)
        self.banner = banner
        self.view = None
        self.container = None
        self.root = None
        self.failed = ""
        self._pictures = _Pictures()
        self._provider = None
        self._serial = 0
        self._t0 = 0.0              # perf_counter when the render thread's clock was about zero
        self._started = False       # the clock was started (after the first show)
        self._seen_first = False    # its first frame reached the screen
        self._first_conn = None
        self._first = None
        self._clock_waits: float | None = None      # macOS: since when a restarted clock is given its moment
        self._settle: QTimer | None = None
        if MAC_CLOCK:
            self._settle = QTimer(self)
            self._settle.setSingleShot(True)
            self._settle.setTimerType(Qt.TimerType.PreciseTimer)
            self._settle.setInterval(int(CLOCK_SETTLE_S * 1000))
            self._settle.timeout.connect(self._clock_settled)
        self._anchor = (0.0, 0.0, 0.0, 0.0, 0.5)     # (perf_counter, clock, speed before, speed after, ease)
        self._rise = (0.0, 1.0, 1.0, 0.9)            # (perf_counter, from, to, ease)
        self._target = None
        self._layers_key = None
        self._refresh = QTimer(self)
        self._refresh.setSingleShot(True)
        self._refresh.setInterval(0)
        self._refresh.timeout.connect(self.refresh_layers)
        self._resume = QTimer(self)
        self._resume.setSingleShot(True)
        self._resume.timeout.connect(self._hold_over)
        self._reanchor = QTimer(self)
        self._reanchor.setInterval(int(REANCHOR_S * 1000))
        self._reanchor.timeout.connect(self._move_anchor)
        self._held_until = 0.0
        self._cover: QImage | None = None    # the old look, taken when a theme change begins
        self._cover_shown = False
        self._cover_drop = QTimer(self)
        self._cover_drop.setSingleShot(True)
        self._cover_drop.timeout.connect(self._drop_cover)
        self._resting = False       # the lines stand still and the view draws nothing: a picture of it shows
        self._rest_picture: QImage | None = None
        self._rest_began = 0.0
        self._rest = QTimer(self)
        self._rest.setSingleShot(True)
        self._rest.timeout.connect(self._try_rest)
        self.load_ms = 0.0

    # --- loading ---------------------------------------------------------------------------------------------
    def load(self) -> bool:
        began = time.perf_counter()
        # the threaded render loop: the lines' animator runs on the render thread (Qt's default on Windows with
        # Direct3D, said here so a driver quirk or another default never moves it to the GUI thread)
        os.environ.setdefault("QSG_RENDER_LOOP", "threaded")
        if MAC_CLOCK and keep_animations_stepping():
            # macOS: the animator's clock follows the computer's time, not a count of the frames drawn. Only
            # with the timer that steps Qt's other animations: with this driver nothing else steps them while
            # the view draws no frame
            os.environ.setdefault(ELAPSED_DRIVER, "1")
        display_adapter()
        try:
            from PySide6.QtQuick import QQuickView, QQuickWindow, QSGRendererInterface

            if not QML_FILE.is_file() or not (QML_DIR / "banner_lines.frag.qsb").is_file():
                self.failed = "the banner's QML is missing"
                return False
            if QQuickWindow.graphicsApi() == QSGRendererInterface.GraphicsApi.Software:
                self.failed = "Qt Quick runs in software here"
                return False
            view = QQuickView()
            view.setFlag(Qt.WindowTransparentForInput, True)
            view.setFlag(Qt.WindowDoesNotAcceptFocus, True)
            view.setResizeMode(QQuickView.SizeRootObjectToView)
            view.setColor(QColor(self.banner.field_colour()))
            import PySide6

            qml_root = Path(PySide6.__file__).resolve().parent / "qml"
            if qml_root.is_dir():
                # the installed build carries only QtQuick and QtQml there (Assets/UVR6.spec QUICK_FILES): said
                # plainly, so it never depends on how the frozen folder tells Qt where its QML is
                view.engine().addImportPath(str(qml_root))
            self._provider = self._pictures.provider()
            view.engine().addImageProvider(PROVIDER, self._provider)
            view.sceneGraphError.connect(self._scene_error)
            view.setSource(QUrl.fromLocalFile(str(QML_FILE)))
            if view.status() != QQuickView.Ready or view.rootObject() is None:
                self.failed = "; ".join(e.toString() for e in view.errors()) or "the banner's QML did not load"
                view.deleteLater()
                return False
            self.view = view
            self.root = view.rootObject()
            from PySide6.QtWidgets import QWidget

            container = QWidget.createWindowContainer(view, self.banner)
            container.setFocusPolicy(Qt.NoFocus)
            container.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            container.setGeometry(self.banner.rect())
            self.container = container
            self._first = _FirstFrame(self)
            self._first_conn = view.frameSwapped.connect(self._first.hit, Qt.ConnectionType.QueuedConnection)
            self.refresh_layers(force=True)
            container.show()
            container.raise_()
            return True
        except Exception as e:  # noqa: BLE001
            self.failed = f"{type(e).__name__}: {e}"
            return False
        finally:
            self.load_ms = (time.perf_counter() - began) * 1000.0

    def _scene_error(self, *args) -> None:
        log.warning("the graphics card banner reported an error (%s), the banner is drawn as before", args)
        self.failed = "scene graph error"
        QTimer.singleShot(0, self.banner.detach_gpu)

    def close(self) -> None:
        self._let_go_of_frames()
        for timer in (self._refresh, self._resume, self._reanchor, self._cover_drop, self._rest):
            timer.stop()
        if self._settle is not None:
            self._settle.stop()
        self._clock_waits = None
        self._resting = False
        self._rest_picture = None
        if self.container is not None:
            self.container.hide()
            self.container.setParent(None)
            self.container.deleteLater()
        self.container = None
        self.view = None
        self.root = None

    # --- the render thread's clock ---------------------------------------------------------------------------
    def on_show(self) -> None:
        """The banner was shown. The first time, the clock starts in the next turn of the event loop, before the
        view's first frame (a UniformAnimator started later stands still on the threaded render loop)."""
        if self.container is not None:
            self.container.setGeometry(self.banner.rect())
        if self._started or self.root is None:
            return
        self._started = True
        QTimer.singleShot(0, self._go)

    def _go(self) -> None:
        if self.root is None:
            return
        self.root.setProperty("go", True)
        self._t0 = time.perf_counter()
        self._reanchor.start()

    def _first_frame(self) -> None:
        if self._seen_first or not self.root or not self.root.property("go"):
            return          # only the first frame after the clock started
        self._seen_first = True
        self._let_go_of_frames()
        self._t0 = time.perf_counter()
        self._push_anchor()     # the anchor in the render thread's time as now known

    def _let_go_of_frames(self) -> None:
        """No more calls per frame (a queued call into Python sixty times a second would wait for Python's lock
        on the GUI thread under a job): disconnected by the connection itself."""
        conn, self._first_conn = self._first_conn, None
        if conn is not None:
            try:
                QObject.disconnect(conn)
            except (RuntimeError, TypeError):
                pass

    def _restart_clock(self) -> None:
        """macOS only (MAC_CLOCK). The render thread's clock starts again at zero, and Python's map of it is
        taken from its first frame, the way the first start does it. Called when the lines stand still and are
        about to move or to be drawn again: standing lines are drawn the same whatever the clock reads, so
        nothing shows, and what the clock did while they stood (a hidden view, a covered or minimized window, a
        sleeping display) no longer matters. Without it they waited for the clock to reach the moment Python
        named, which could be a long way off."""
        if self.root is None or not self._started:
            return
        self.root.setProperty("go", False)
        # a stopped animator hands the value it reached back to the item. The next frame would be drawn with
        # that old reading and the new anchor (the lines somewhere else for one frame, measured), so the item
        # gets the zero the new run starts from
        for item in self.root.childItems():
            if item.property("time") is not None and item.property("fragmentShader") is not None:
                item.setProperty("time", 0.0)
        self.root.setProperty("go", True)
        self._t0 = time.perf_counter()
        self._seen_first = False
        if self._first_conn is None and self.view is not None and self._first is not None:
            self._first_conn = self.view.frameSwapped.connect(self._first.hit, Qt.ConnectionType.QueuedConnection)
        # The restart reaches the render thread with the view's next synchronization, and until then the old
        # run goes on writing its reading there (it can overwrite the zero above). So for a moment the lines
        # are given as standing where they are, whatever the clock reads (_push_anchor), then they go on
        if self._settle is not None:
            if self._clock_waits is None:
                self._clock_waits = self._t0
            self._settle.start()

    def _clock_settled(self) -> None:
        """macOS only. The restarted clock has had its moment (CLOCK_SETTLE_S): the lines and the swing go on
        from where they were given as standing, their anchors moved on by as long as that took."""
        since, self._clock_waits = self._clock_waits, None
        if since is None:
            return
        waited = time.perf_counter() - since
        at, c0, v0, v1, ease = self._anchor
        self._anchor = (at + waited, c0, v0, v1, ease)
        r_at, r0, r1, r_ease = self._rise
        self._rise = (r_at + waited, r0, r1, r_ease)
        self._push_anchor()

    def started(self) -> bool:
        return self._started

    def _rt(self, at: float) -> float:
        """The render thread's time at perf_counter ``at``, as the shader reads it."""
        return (at - self._t0) % PERIOD if self._t0 else 0.0

    def clock(self, now: float | None = None) -> float:
        """The lines' clock now (what the shader draws), for the banner's own paint (a picture of it)."""
        now = time.perf_counter() if now is None else now
        at, c0, v0, v1, ease = self._anchor
        return clock_at(now - at, c0, v0, v1, ease)

    def speed(self, now: float | None = None) -> float:
        now = time.perf_counter() if now is None else now
        at, _c0, v0, v1, ease = self._anchor
        return speed_at(now - at, v0, v1, ease)

    def rise(self, now: float | None = None) -> float:
        now = time.perf_counter() if now is None else now
        at, r0, r1, ease = self._rise
        return rise_at(now - at, r0, r1, ease)

    def steer(self, target: float, ease: float) -> None:
        """Ease the lines' speed to ``target`` (0 standing still, 1 full speed) over ``ease`` seconds, from
        where and how fast they go now."""
        if self._target == target:
            if target == 0.0:
                self._rest_soon(0.0)
            return
        was_resting = self._resting
        if target > 0.0:
            self.wake()
        now = time.perf_counter()
        self._target = target
        c, v = self.clock(now), self.speed(now)
        if MAC_CLOCK and target > 0.0 and v == 0.0 and not was_resting:
            self._restart_clock()       # from standing still without a rest (wake did it after a rest)
        if abs(v - target) < 1e-6:
            ease = 1e-4
        self._anchor = (now, c, v, float(target), float(ease))
        self._push_anchor()
        if target == 0.0:
            self._rest_soon(ease)

    def stand(self) -> None:
        """The lines stand still where they are, at once (Reduce motion, a theme change's pictures)."""
        now = time.perf_counter()
        c = self.clock(now)
        self._target = 0.0
        self._anchor = (now, c, 0.0, 0.0, 1e-4)
        self._push_anchor()
        self._sync_now()
        self._rest_soon(0.0)

    # --- resting: nothing drawn while the lines stand still -------------------------------------------------------
    def _rest_soon(self, after: float) -> None:
        """The lines are to stand still: the view rests once they do (``after`` seconds from now, plus a moment)."""
        if self._target == 0.0 and self.view is not None and not self._resting:
            self._rest.start(int((max(0.0, float(after)) + REST_AFTER_S) * 1000))

    def _try_rest(self) -> None:
        """The lines stand still for good: a picture of the view's last frame goes into the banner beneath (the
        same pixels) and the view is hidden, so the render thread draws nothing until they move again or what
        the view shows changes (wake)."""
        if self._resting or self.view is None or self.container is None or self._target != 0.0:
            return
        now = time.perf_counter()
        at, _c0, _v0, v1, ease = self._anchor
        r_at, _r0, _r1, r_ease = self._rise
        wait = max(at + ease - now, r_at + r_ease - now, self._held_until - now)
        if wait > 0.0 or self._cover is not None or self._cover_shown or not self._seen_first:
            self._rest.start(int((max(0.0, wait) + REST_AFTER_S) * 1000))   # still slowing, easing or fading
            return
        if v1 != 0.0:
            return
        banner = self.banner
        window = banner.window()
        if not banner.isVisible() or (window is not None and window.isMinimized()):
            return          # nothing is drawn now anyway: tried again when the window shows (steer)
        if not self.view.isExposed():
            self._rest.start(int(REST_AFTER_S * 1000))     # the view is about to show: tried again in a moment
            return
        try:
            picture = self.view.grabWindow()
        except RuntimeError:
            return
        dpr = picture.devicePixelRatio() if not picture.isNull() else 0.0
        if dpr <= 0.0 or abs(picture.width() / dpr - banner.width()) > 1.0 or abs(picture.height() / dpr - banner.height()) > 1.0:
            self._rest.start(int(REST_AFTER_S * 1000))     # the view has not reached the banner's new size yet
            return
        self._rest_picture = picture
        self._resting = True
        QWidget.repaint(banner)         # the picture is there beneath before the view goes
        self.container.hide()
        self._rest_began = time.perf_counter()

    def wake(self) -> None:
        """The view draws again: the lines are about to move, or what it shows changes."""
        self._rest.stop()
        if not self._resting:
            return
        self._resting = False
        self._rest_picture = None
        container = self.container
        if container is not None:
            container.setGeometry(self.banner.rect())
            container.show()
            container.raise_()
        if MAC_CLOCK:
            self._restart_clock()       # macOS: no guess at what the clock did meanwhile, it starts again
        elif self._t0:
            # hidden, the view's clock stood (measured, tl_bgr1): Python's map of it moves on by as long, so the
            # lines go on from where they stand when they next move
            self._t0 += time.perf_counter() - self._rest_began
        self._push_anchor()

    def resting(self) -> bool:
        return self._resting

    def rest_picture(self) -> QImage | None:
        """The view's last frame while it rests (the banner beneath paints it), else None."""
        return self._rest_picture if self._resting else None

    def _move_anchor(self) -> None:
        """At a steady speed the anchor moves on (the same motion), so it never nears half the clock's period."""
        now = time.perf_counter()
        at, _c0, _v0, v1, ease = self._anchor
        if now - at < ease:
            return
        self._anchor = (now, self.clock(now), v1, v1, 1e-4)
        at_r, _r0, r1, ease_r = self._rise
        if now - at_r >= ease_r:
            self._rise = (now, r1, r1, 1e-4)
        self._push_anchor()

    def set_rise(self, target: float, ease: float = 0.9) -> None:
        now = time.perf_counter()
        current = self.rise(now)
        if abs(self._rise[2] - target) < 1e-6:
            return
        self.wake()
        now = time.perf_counter()
        current = self.rise(now)
        self._rise = (now, current, float(target), float(ease))
        self._push_anchor()
        self._rest_soon(ease)

    def _push_anchor(self) -> None:
        if self.root is None:
            return
        at, c0, v0, v1, ease = self._anchor
        r_at, r0, r1, r_ease = self._rise
        if self._clock_waits is not None:
            # macOS, while a restarted clock has its moment (_restart_clock): the lines and the swing are given
            # as standing where they were when it began, which is drawn the same whatever the clock reads
            then = self._clock_waits
            c0, r0 = clock_at(then - at, c0, v0, v1, ease), rise_at(then - r_at, r0, r1, r_ease)
            v0 = v1 = 0.0
            r1 = r0
        root = self.root
        root.setProperty("anchorT", self._rt(at))
        root.setProperty("anchorC", c0)
        root.setProperty("speedFrom", v0)
        root.setProperty("speedTo", v1)
        root.setProperty("speedEase", ease)
        root.setProperty("riseT", self._rt(r_at))
        root.setProperty("riseFrom", r0)
        root.setProperty("riseTo", r1)
        root.setProperty("riseEase", r_ease)

    def _sync_now(self) -> None:
        """Hand what changed to the render thread now, not at the next turn of the event loop (a restyle about to
        hold the GUI thread would otherwise leave the lines moving on the old state)."""
        if self.view is None:
            return
        try:
            QCoreApplication.sendEvent(self.view, QEvent(QEvent.UpdateRequest))
        except RuntimeError:
            pass

    # --- holds and the theme change -----------------------------------------------------------------------------
    def hold(self, ms: int) -> None:
        """A theme change: the lines stand where they are now. The first call (``ms`` 0, before the restyle)
        pictures the old look for the cover; the second (the fade's length) lays that picture over the new look
        and fades it out with the window, then the lines gather speed again."""
        self.wake()
        self.stand()
        if ms <= 0:
            self._cover = self.banner.picture_now()
            self._cover_drop.start(3000)        # a change that never fades: the cover is dropped unused
            return
        self.refresh_layers()                   # the new look under the cover, in the same hand over
        fade = max(1, int(ms) - 40)
        if self._cover is not None and self.root is not None:
            self._serial += 1
            self._pictures.images["cover"] = self._cover
            self.root.setProperty("coverSource", QUrl(f"image://{PROVIDER}/cover?{self._serial}"))
            self.root.setProperty("coverFadeMs", fade)
            self.root.setProperty("coverSerial", self._serial)
            self._cover = None
            self._cover_shown = True
            self._cover_drop.start(fade + 400)
        self._held_until = time.perf_counter() + ms / 1000.0
        self._resume.start(int(ms))

    def _hold_over(self) -> None:
        self._held_until = 0.0
        self._target = None
        self.banner._update_timer()

    def held(self) -> bool:
        return time.perf_counter() < self._held_until

    def _drop_cover(self) -> None:
        self._cover = None
        self._pictures.images.pop("cover", None)
        if self.root is not None and self._cover_shown:
            self._cover_shown = False
            self.root.setProperty("coverFadeMs", 0)
            self.root.setProperty("coverSource", QUrl())
            self._serial += 1
            self.root.setProperty("coverSerial", self._serial)

    # --- the two pictures ------------------------------------------------------------------------------------------
    def schedule_layers(self) -> None:
        if not self._refresh.isActive():
            self._refresh.start()

    def refresh_layers(self, force: bool = False) -> None:
        """The field and dots, and the masthead's foot, logo and switch, painted again when something about
        them changed, plus the lines' own values (colours, where they run, the floor over the logo)."""
        self._refresh.stop()
        root, banner = self.root, self.banner
        if root is None:
            return
        if self.container is not None and self.container.geometry() != banner.rect():
            self.container.setGeometry(banner.rect())
        key = banner.layers_key()
        if not force and key == self._layers_key:
            return
        self.wake()
        self._layers_key = key
        under, over = banner.layer_pictures()
        self._serial += 1
        self._pictures.images["under"] = under
        self._pictures.images["over"] = over
        if self.view is not None:
            self.view.setColor(QColor(banner.field_colour()))
        for name, value in banner.line_values().items():
            root.setProperty(name, value)
        root.setProperty("underSource", QUrl(f"image://{PROVIDER}/under?{self._serial}"))
        root.setProperty("overSource", QUrl(f"image://{PROVIDER}/over?{self._serial}"))
        self._rest_soon(0.0)        # standing lines rest again once the new pictures are drawn
