"""How much longer a run takes, from the pace of its own progress bar.

The bar is made of passes of equal size (a model on a file), and inside a pass the time per percent is the
same once the model is loaded. So the pace is measured in the pass that runs now, from WARM_UP on (loading the
model and preparing the song say nothing about it), over a window of the last reports. What is left is the
rest of this pass at that pace, plus the passes still to come at the length the finished ones had. In an
ensemble on several files that is the length the same model had on the files before. Where the files' lengths
are known (``set_audio``, read from their headers when the run starts), a pass to come is that model's seconds
per second of audio times its own file's length: a 10 minute song after a 3 minute one is not taken for another
3 minutes.

``TimeLeft`` is fed the progress the window already gets (``progress``) and asked about once a second
(``shown``). The number it gives counts down and never goes up: when the estimate moves, the countdown runs
faster or slower for a moment until both agree. When it was far off (a much slower model, a much shorter song),
the number goes away and comes back once the new pace is steady.

No Qt, no torch and no clock of its own: every call is handed the run's time in seconds
(``run_clock.elapsed``, which leaves out the time a question waited for the user).
"""
from __future__ import annotations

from collections import deque

WARM_UP = 0.11          # of a pass: before this the model loads and the song is prepared
WORK_END = 0.90         # of a pass: here the model is done, saving the stems is the rest
MIN_PART = 0.01         # of a pass: at least this much was watched before the pace counts
MIN_WATCH_S = 4.0       # and for at least this long
MIN_REPORTS = 3
WINDOW_S = 30.0         # the pace comes from the last 30 seconds, or the last half of the pass when longer
SETTLE_S = 2.0          # the estimate agrees with itself for this long before it is shown
SHORTEST_S = 10.0       # a run with less than this left when it is first known shows nothing
OVERDUE_S = 10.0        # a number that stands at the end this long goes away
SPEED_MAX = 3.0         # the countdown never runs faster than this
SPEED_MIN = 0.3         # and never slower
FAR_OFF = 1.25          # a countdown this far over or under the estimate hides and comes back: it cannot go up, and
                        # running slower or faster to catch up would take an overnight run hours
CATCH_UP_S = 20.0       # a difference to the estimate is gone in about this long, or in a quarter of what is left
ENOUGH_PASSES = 3       # that many finished passes say enough without the pace of the one that runs now


def _by_length(timed: list, audio: float) -> float:
    """How long a pass on ``audio`` seconds of audio takes, from finished ones: (their seconds, their audio).
    Songs of different lengths show what a pass costs whatever its length (loading the model) and what each
    second of audio adds; until then it goes by seconds per second of audio."""
    rate = sum(seconds for seconds, _ in timed) / sum(length for _, length in timed)
    lengths = [length for _, length in timed]
    if len(timed) >= 2 and max(lengths) > 1.2 * min(lengths):
        mean_a = sum(lengths) / len(lengths)
        mean_s = sum(seconds for seconds, _ in timed) / len(timed)
        spread = sum((length - mean_a) ** 2 for length in lengths)
        slope = sum((length - mean_a) * (seconds - mean_s) for seconds, length in timed) / spread
        fixed = mean_s - slope * mean_a
        if slope > 0 and fixed >= 0:
            return fixed + slope * audio
    return rate * audio


def clock_text(seconds: int) -> str:
    """85 -> "1:25", 3900 -> "1:05:00"."""
    seconds = max(0, int(seconds))
    hours, minutes, rest = seconds // 3600, seconds // 60 % 60, seconds % 60
    return f"{hours}:{minutes:02d}:{rest:02d}" if hours else f"{minutes}:{rest:02d}"


def rounded(seconds: float) -> int:
    """The seconds as they are shown: in steps of 5, of 15 from ten minutes and of 60 from an hour, never 0."""
    step = 5 if seconds < 600 else 15 if seconds < 3600 else 60
    return max(5, int(step * round(seconds / step)))


class TimeLeft:
    """The estimate of one run (a new one per run). ``files``: how many files the run works on, so it can
    tell which passes are the same model."""

    def __init__(self, work_end: float = WORK_END, files: int = 1) -> None:
        self.work_end = min(1.0, max(WARM_UP + 0.05, float(work_end)))
        self.files = max(1, int(files))
        self.passes = 1
        self._index = 0                 # the pass that runs now, from 0
        self._part = 0.0                # how far into it
        self._began = 0.0               # when it began
        self._reported = 0.0            # when the last report came
        self._work_done = None          # when its model was done (work_end reached)
        self._reports: deque = deque()  # (time, part) inside the model's work, oldest first
        self._working = 0.0             # when the first of them came
        self._lengths: dict = {}        # pass -> its seconds, for every finished one
        self._tails: list = []          # seconds from the end of the model's work to the end of the pass
        self._left = None               # the countdown on show (None: nothing shown)
        self._at = 0.0                  # when it was last moved
        self._trial = None              # (time, estimate) while a first estimate proves itself
        self._at_end = None             # since when the countdown stands at zero
        self._audio = None              # each file's length in seconds, None where unknown (set_audio)

    def set_audio(self, seconds) -> None:
        """The run's files' lengths in seconds as they run (after Sample Mode or a range), in the order they run,
        None for one that is not known. Until this comes, and for those, it goes as without."""
        try:
            found = [float(s) if isinstance(s, (int, float)) and 0 < s < 1e7 else None for s in (seconds or ())]
        except Exception:  # noqa: BLE001 (a nicety: never an error for the run)
            found = []
        self._audio = found if any(s is not None for s in found) else None

    def _models(self) -> int:
        return self.passes // self.files if self.passes % self.files == 0 else self.passes

    def _audio_of(self, index: int):
        """The length of the file pass ``index`` works on, or None."""
        if not self._audio or self.passes % self.files:
            return None
        file = index // self._models()
        return self._audio[file] if 0 <= file < len(self._audio) else None

    # --- what comes in ------------------------------------------------------------------------
    def progress(self, percent: float, now: float, passes: int = 1) -> None:
        """The bar stands at ``percent`` (0 to 100) at ``now``. ``passes``: how many the bar is made of."""
        passes = max(1, int(passes))
        if passes != self.passes:
            # known only once the run counted its work: what was watched before belongs to another scale
            self.passes = passes
            self._index = 0
            self._reports.clear()
            self._work_done = None
        place = min(max(float(percent), 0.0), 100.0) / 100.0 * passes
        index = min(int(place + 1e-6), passes - 1)
        part = min(max(place - index, 0.0), 1.0)
        index_moved = index != self._index
        if index_moved:
            if index == self._index + 1:
                self._lengths[self._index] = max(0.0, now - self._began)
                if self._work_done is not None:
                    self._tails.append(max(0.0, now - self._work_done))
            self._index, self._began, self._work_done = index, now, None    # passes jumped over were never run
            self._reports.clear()
        elif part < self._part - 0.05:
            # the model starts over (out of memory, the CPU took over): its pace is another one now
            self._reports.clear()
            self._work_done = None
            self._part, self._reported = part, now
        if part > self._part or index_moved:
            self._part, self._reported = part, now
        if part >= self.work_end - 1e-6:
            if self._work_done is None:
                self._work_done = now
        elif part >= WARM_UP and (not self._reports or part > self._reports[-1][1]):
            if not self._reports:
                self._working = now
            self._reports.append((now, part))
            keep = max(WINDOW_S, 0.5 * (now - self._working))
            while len(self._reports) > MIN_REPORTS and now - self._reports[1][0] >= keep:
                self._reports.popleft()

    # --- the estimate ---------------------------------------------------------------------------
    def _pace(self):
        """Seconds per whole pass at the pace of the last reports, or None while it is not known."""
        if len(self._reports) < MIN_REPORTS:
            return None
        (t0, p0), (t1, p1) = self._reports[0], self._reports[-1]
        if p1 - p0 < MIN_PART - 1e-9 or t1 - t0 < MIN_WATCH_S:
            return None
        return (t1 - t0) / (p1 - p0)

    def _tail(self, pace) -> float:
        """The seconds from the end of the model's work to the end of the pass."""
        if self._tails:
            return sum(self._tails) / len(self._tails)
        return min(5.0, max(1.0, 0.03 * pace)) if pace else 1.0

    def _usual(self, index: int, lengths: dict):
        """How long pass ``index`` takes going by ``lengths``: the same model's passes, else all of them. Where
        the files' lengths are known, at their seconds per second of audio times the length of this pass's file."""
        models = self._models()
        same = [(done, seconds) for done, seconds in lengths.items() if done % models == index % models]
        known = same or list(lengths.items())
        if not known:
            return None
        audio = self._audio_of(index)
        if audio is not None:
            timed = [(seconds, self._audio_of(done)) for done, seconds in known if self._audio_of(done) is not None]
            if timed:
                return _by_length(timed, audio)
        return sum(seconds for _, seconds in known) / len(known)

    def seconds(self, now: float):
        """The plain estimate of the seconds left, or None while there is nothing to go by."""
        spent = max(0.0, now - self._began)
        pace = self._pace()
        usual = self._usual(self._index, self._lengths)
        if self._work_done is not None:
            here = max(0.0, self._tail(pace) - (now - self._work_done))
        elif pace is not None:
            work = max(0.0, (self.work_end - self._part) * pace - (now - self._reported))
            here = work + (self._tail(pace) if self.work_end < 1.0 else 0.0)
        elif usual is not None and (len(self._lengths) > 1 or usual >= SHORTEST_S):
            here = max(0.0, usual - spent)
        else:
            return None
        coming = self.passes - self._index - 1
        if coming <= 0:
            return here
        lengths = dict(self._lengths)
        if pace is not None or not lengths:
            lengths[self._index] = spent + here
        return here + sum(self._usual(index, lengths) for index in range(self._index + 1, self.passes))

    # --- the countdown --------------------------------------------------------------------------
    def shown(self, now: float):
        """The whole seconds to show at ``now``, or None while nothing is shown."""
        estimate = self.seconds(now)
        if estimate is None:
            return self._hide()
        if self._left is None:
            return self._try(estimate, now)
        passed = now - self._at         # below zero when a wait for the user was taken out of the run's time
        self._at = now
        speed = 1.0 + (self._left - estimate) / max(CATCH_UP_S, 0.25 * estimate)
        speed = min(SPEED_MAX, max(SPEED_MIN, speed)) if passed > 0 else 1.0
        self._left = max(0.0, self._left - passed * speed)
        if self._left > FAR_OFF * estimate + 30.0 or estimate > FAR_OFF * self._left + 30.0:
            self._hide()                # far off: not a number to correct in front of the user
            return self._try(estimate, now)
        if self._left > 2.5:
            self._at_end = None
        elif self._at_end is None:
            self._at_end = now
        elif now - self._at_end >= OVERDUE_S:
            return None                 # longer than thought at the very end: no number instead of a wrong one
        return rounded(self._left)

    def overdue(self) -> bool:
        """Whether the countdown is over and the run is not: nothing is left to estimate."""
        return self._at_end is not None

    def _try(self, estimate: float, now: float):
        """The first estimate is shown once it has agreed with itself for SETTLE_S. It needs the pace of the
        pass that runs now: the song before may have been twice as long."""
        if self._work_done is None and self._pace() is None and len(self._lengths) < ENOUGH_PASSES:
            self._trial = None
            return None
        if self._trial is not None and self._trial[0] <= now:
            since, first = self._trial
            expected = first - (now - since)
            if abs(estimate - expected) <= 0.15 * first + 2.0:
                if now - since >= SETTLE_S and estimate >= SHORTEST_S:
                    self._trial, self._at_end = None, None
                    self._left, self._at = estimate, now
                    return rounded(estimate)
                return None
        self._trial = (now, estimate)
        return None

    def _hide(self):
        self._left = self._trial = self._at_end = None
        return None


__all__ = ["TimeLeft", "clock_text", "rounded", "WORK_END"]
