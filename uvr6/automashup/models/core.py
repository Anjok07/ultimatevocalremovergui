"""Typed data models passed between pipeline stages.

Every important stage of the pipeline exchanges these structured objects
instead of loose dictionaries.  All models are JSON-serializable via
``to_dict`` / ``from_dict`` so they can be cached and written to export
metadata sidecars.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

PITCH_CLASS_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Stem types (Mashup mode). "unassigned" means no stem-aware handling.
STEM_UNASSIGNED = "unassigned"
STEM_VOCALS = "vocals"
STEM_INSTRUMENTAL = "instrumental"
STEM_DRUMS = "drums"
STEM_BASS = "bass"
STEM_OTHER = "other"
STEM_MIXTURE = "mixture"
STEM_TYPES = [STEM_UNASSIGNED, STEM_VOCALS, STEM_INSTRUMENTAL, STEM_DRUMS,
              STEM_BASS, STEM_OTHER, STEM_MIXTURE]


def _asdict(obj: Any) -> Any:
    """Recursively convert dataclasses / lists / tuples to plain JSON types."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _asdict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [_asdict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _asdict(v) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# Track & analysis
# ---------------------------------------------------------------------------

@dataclass
class Track:
    """A user-imported audio file plus lightweight file metadata."""

    path: str
    display_name: str = ""
    duration: float = 0.0            # seconds (original file)
    sample_rate: int = 0             # original sample rate
    channels: int = 0
    file_hash: str = ""              # content hash for cache invalidation
    stem_type: str = STEM_UNASSIGNED  # vocals/instrumental/bass/other/mixture
    linear_vocal: bool = False        # treat a vocal stem as a continuous
                                      # topline (Linear Vocal Mode)
    analysis: Optional["AnalysisResult"] = None

    def __post_init__(self) -> None:
        if not self.display_name:
            import os
            self.display_name = os.path.basename(self.path)

    @property
    def analyzed(self) -> bool:
        return self.analysis is not None

    def to_dict(self) -> Dict[str, Any]:
        d = _asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Track":
        analysis = d.get("analysis")
        return cls(
            path=d["path"],
            display_name=d.get("display_name", ""),
            duration=d.get("duration", 0.0),
            sample_rate=d.get("sample_rate", 0),
            channels=d.get("channels", 0),
            file_hash=d.get("file_hash", ""),
            stem_type=d.get("stem_type", STEM_UNASSIGNED),
            linear_vocal=bool(d.get("linear_vocal", False)),
            analysis=AnalysisResult.from_dict(analysis) if analysis else None,
        )


@dataclass
class BeatGrid:
    """Beat and bar structure of a track (times in seconds, analysis-domain)."""

    bpm: float = 0.0
    bpm_confidence: float = 0.0       # 0..1, stability of the tempo estimate
    beat_times: List[float] = field(default_factory=list)
    downbeat_phase: int = 0           # index into beat_times of the first downbeat
    beats_per_bar: int = 4

    @property
    def n_beats(self) -> int:
        return len(self.beat_times)

    @property
    def beat_period(self) -> float:
        return 60.0 / self.bpm if self.bpm > 0 else 0.0

    def downbeats(self) -> List[float]:
        return self.beat_times[self.downbeat_phase::self.beats_per_bar]

    def nearest_beat_index(self, t: float) -> int:
        if not self.beat_times:
            return 0
        best, best_d = 0, float("inf")
        for i, bt in enumerate(self.beat_times):
            d = abs(bt - t)
            if d < best_d:
                best, best_d = i, d
        return best

    def nearest_downbeat(self, t: float) -> float:
        dbs = self.downbeats()
        if not dbs:
            return t
        return min(dbs, key=lambda x: abs(x - t))

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BeatGrid":
        return cls(**d)


@dataclass
class Segment:
    """A structural region of a song (times in seconds)."""

    start: float
    end: float
    label: str = "section"            # heuristic: intro/verse/chorus/break/outro/section
    energy: float = 0.0               # mean RMS (normalized 0..1 vs track max)
    brightness: float = 0.0           # mean spectral centroid, normalized
    density: float = 0.0              # onset density, normalized
    chroma_mean: List[float] = field(default_factory=list)  # 12 values
    index: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Segment":
        return cls(**d)


@dataclass
class KeyEstimate:
    tonic: int = 0                    # pitch class 0..11 (C=0)
    mode: str = "major"               # "major" | "minor"
    confidence: float = 0.0           # 0..1

    @property
    def name(self) -> str:
        return f"{PITCH_CLASS_NAMES[self.tonic % 12]} {self.mode}"

    @property
    def relative_name(self) -> str:
        """The relative major/minor sharing this key's pitch content."""
        if self.mode == "major":
            return f"{PITCH_CLASS_NAMES[(self.tonic + 9) % 12]} minor"
        return f"{PITCH_CLASS_NAMES[(self.tonic + 3) % 12]} major"

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KeyEstimate":
        return cls(**d)


@dataclass
class AnalysisResult:
    """Everything the analysis stage learns about a track.

    Time-series (energy curve, chroma) are stored downsampled so the whole
    object stays JSON-cacheable at a reasonable size.
    """

    analysis_sr: int = 22050
    hop_length: int = 512
    duration: float = 0.0
    rms: float = 0.0
    beat_grid: BeatGrid = field(default_factory=BeatGrid)
    key: KeyEstimate = field(default_factory=KeyEstimate)
    segments: List[Segment] = field(default_factory=list)
    energy_curve: List[float] = field(default_factory=list)       # per-beat RMS 0..1
    centroid_curve: List[float] = field(default_factory=list)     # per-beat centroid, normalized
    onset_density_curve: List[float] = field(default_factory=list)  # per-beat
    chroma_mean: List[float] = field(default_factory=list)        # 12 values, global
    warnings: List[str] = field(default_factory=list)
    params_fingerprint: str = ""      # analysis parameter fingerprint for cache invalidation
    bpm_override: Optional[float] = None
    key_override_tonic: Optional[int] = None
    key_override_mode: Optional[str] = None

    @property
    def effective_bpm(self) -> float:
        return self.bpm_override if self.bpm_override else self.beat_grid.bpm

    @property
    def effective_key(self) -> KeyEstimate:
        """Detected key, unless the user overrode it (confidence 1.0)."""
        if self.key_override_tonic is not None and self.key_override_mode:
            return KeyEstimate(tonic=int(self.key_override_tonic) % 12,
                               mode=self.key_override_mode, confidence=1.0)
        return self.key

    def phrase_windows(self, bars: int = 8) -> List[Tuple[float, float]]:
        """Candidate phrase windows of ``bars`` bars aligned to downbeats."""
        dbs = self.beat_grid.downbeats()
        out: List[Tuple[float, float]] = []
        for i in range(0, max(0, len(dbs) - bars), max(1, bars // 2)):
            out.append((dbs[i], dbs[i + bars]))
        return out

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AnalysisResult":
        return cls(
            analysis_sr=d.get("analysis_sr", 22050),
            hop_length=d.get("hop_length", 512),
            duration=d.get("duration", 0.0),
            rms=d.get("rms", 0.0),
            beat_grid=BeatGrid.from_dict(d.get("beat_grid", {})),
            key=KeyEstimate.from_dict(d.get("key", {})),
            segments=[Segment.from_dict(s) for s in d.get("segments", [])],
            energy_curve=d.get("energy_curve", []),
            centroid_curve=d.get("centroid_curve", []),
            onset_density_curve=d.get("onset_density_curve", []),
            chroma_mean=d.get("chroma_mean", []),
            warnings=d.get("warnings", []),
            params_fingerprint=d.get("params_fingerprint", ""),
            bpm_override=d.get("bpm_override"),
            key_override_tonic=d.get("key_override_tonic"),
            key_override_mode=d.get("key_override_mode"),
        )


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

@dataclass
class ScoreComponent:
    name: str
    value: float                      # 0..1 contribution before weighting
    weight: float
    reason: str = ""

    @property
    def weighted(self) -> float:
        return self.value * self.weight

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)


@dataclass
class CompatibilityScore:
    total: float = 0.0                # 0..1
    components: List[ScoreComponent] = field(default_factory=list)

    def reasons(self) -> List[str]:
        return [c.reason for c in self.components if c.reason]

    def breakdown_text(self) -> str:
        lines = [f"Overall: {self.total:.2f}"]
        for c in sorted(self.components, key=lambda c: -c.weight):
            lines.append(f"  {c.name:<22} {c.value:>5.2f} x {c.weight:.2f}"
                         + (f"  ({c.reason})" if c.reason else ""))
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CompatibilityScore":
        return cls(
            total=d.get("total", 0.0),
            components=[ScoreComponent(**c) for c in d.get("components", [])],
        )


@dataclass
class TransitionCandidate:
    """A concrete proposal: leave track A at a point, enter track B at a point."""

    track_a_path: str = ""
    track_b_path: str = ""
    mode: str = "beatmatched"         # crossfade | beatmatched | overlay
    a_exit_time: float = 0.0          # seconds in A (original time domain)
    b_entry_time: float = 0.0         # seconds in B
    a_segment_index: int = -1
    b_segment_index: int = -1
    transition_beats: int = 16
    target_bpm: float = 0.0
    stretch_ratio_b: float = 1.0      # applied to B to reach target BPM
    pitch_shift_b: float = 0.0        # semitones applied to B
    fine_offset: float = 0.0          # extra seconds nudging B for envelope alignment
    overlay_duration_beats: int = 0   # for overlay mode
    score: CompatibilityScore = field(default_factory=CompatibilityScore)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TransitionCandidate":
        d = dict(d)
        score = d.pop("score", None)
        obj = cls(**{k: v for k, v in d.items() if k in {f.name for f in dataclasses.fields(cls)} - {"score"}})
        if score:
            obj.score = CompatibilityScore.from_dict(score)
        return obj


@dataclass
class MashupPlan:
    """Ordered tracks plus one transition between each neighboring pair."""

    track_paths: List[str] = field(default_factory=list)
    transitions: List[TransitionCandidate] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)


# ---------------------------------------------------------------------------
# Rendering / export
# ---------------------------------------------------------------------------

@dataclass
class RenderSettings:
    output_sr: int = 44100
    stereo: bool = True
    stretch_backend: str = "auto"     # auto | rubberband | builtin
    transition_beats: int = 16
    max_stretch_pct: float = 8.0      # max tempo change in percent
    max_pitch_semitones: float = 2.0
    allow_pitch_shift: bool = True
    conservative: bool = True         # prefer transitions over overlays
    normalize_output: bool = True
    target_peak_dbfs: float = -1.0
    eq_sweeps: bool = True
    ducking: bool = True
    trim_silence: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)


# ---------------------------------------------------------------------------
# Mashup mode (sustained layering), separate from the transition system
# ---------------------------------------------------------------------------

@dataclass
class MashupSettings:
    """Settings specific to Mashup (Combine Tracks) mode."""

    section_bars: int = 8             # length of each layered section
    layer_coverage: float = 0.6       # target fraction of the base laid over (0..1)
    min_section_score: float = 0.5    # sections below this stay base-only
    max_consecutive_sections: int = 3 # force a breather after this many in a row
    overlay_hp_hz: float = 160.0      # high-pass on the overlay to clear the low end
    overlay_gain_db: float = -2.0     # overlay level relative to RMS-matched base
    duck_db: float = -3.5             # base duck depth under the overlay
    edge_fade_bars: float = 1.0       # overlay fade in/out length at span edges
    edge_fades: bool = True           # False: only click-safe micro-fades;
                                      # True: fades applied selectively, 
                                      # confident entries/exits skip the ramp
    prefer_continuity: bool = True    # keep overlay phrases temporally coherent
    beat_lock: bool = False           # UVR6 (off by default): each remix track's tempo
                                      # and each part's start corrected from its drum hits against the main's
    seamless_edges: bool = True       # UVR6 (no audible seams): each part comes in
                                      # from a beat before its start and leaves over its last bar, equal
                                      # power, ending on the bar line, the main track's dip following it

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)


@dataclass
class MashupSection:
    """One layered span: overlay audio riding on top of the base track.

    Times are in each track's *original* time domain (like TransitionCandidate).
    """

    base_start: float = 0.0           # seconds into the base track
    base_end: float = 0.0
    overlay_start: float = 0.0        # seconds into the overlay track
    overlay_end: float = 0.0
    bars: int = 8
    score: float = 0.0
    reason: str = ""

    @property
    def duration(self) -> float:
        return self.base_end - self.base_start

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MashupSection":
        return cls(**d)


@dataclass
class MashupLayerPlan:
    """Full mashup blueprint: base backbone + overlay sections + global targets."""

    base_path: str = ""
    overlay_path: str = ""
    base_stem: str = STEM_UNASSIGNED     # stem-aware only when != unassigned
    overlay_stem: str = STEM_UNASSIGNED
    target_bpm: float = 0.0
    overlay_stretch_ratio: float = 1.0
    overlay_pitch_shift: float = 0.0  # semitones
    sections: List[MashupSection] = field(default_factory=list)
    coverage: float = 0.0             # achieved fraction of base covered
    quality: float = 0.0              # mean section score, for role comparison
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MashupLayerPlan":
        d = dict(d)
        secs = [MashupSection.from_dict(s) for s in d.pop("sections", [])]
        obj = cls(**{k: v for k, v in d.items()
                     if k in {f.name for f in dataclasses.fields(cls)} - {"sections"}})
        obj.sections = secs
        return obj


# ---------------------------------------------------------------------------
# Song Builder mode (full new-song arrangement), separate from transitions
# and from Mashup mode, but reuses the mashup layering machinery.
# ---------------------------------------------------------------------------

@dataclass
class SongBuilderSettings:
    """Settings for Song Builder (Arrangement) mode."""

    structure: str = "intro,verse,chorus,verse,chorus,break,chorus,outro"
    intro_bars: int = 4
    verse_bars: int = 8
    chorus_bars: int = 8
    break_bars: int = 4
    bridge_bars: int = 8
    outro_bars: int = 4
    default_bars: int = 8            # for custom labels in the structure
    enable_layering: bool = True     # mashup-style overlaps inside sections
    layer_min_score: float = 0.55    # vertical-compat gate for overlays
    max_chorus_overlays: int = 2     # choruses may stack up to N overlays
    crossfade_beats: int = 2         # seam length between sections
    base_track_path: str = ""        # when set: preserve this track as the
                                     # backbone of every section and only
                                     # layer compatible parts (esp. vocals)
                                     # from other tracks into it

    def bars_for(self, label: str) -> int:
        return {
            "intro": self.intro_bars, "verse": self.verse_bars,
            "chorus": self.chorus_bars, "drop": self.chorus_bars,
            "break": self.break_bars, "bridge": self.bridge_bars,
            "outro": self.outro_bars,
        }.get(label, self.default_bars)

    def labels(self) -> List[str]:
        return [s.strip().lower() for s in self.structure.split(",") if s.strip()]

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)


@dataclass
class SongOverlay:
    """One layer stacked inside a song section (mashup-style)."""

    path: str = ""
    stem: str = STEM_UNASSIGNED
    start: float = 0.0               # seconds in the source track (original domain)
    end: float = 0.0
    score: float = 0.0
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SongOverlay":
        return cls(**d)


@dataclass
class SongSection:
    """One slot of the new song's arrangement."""

    label: str = "verse"             # intro/verse/chorus/break/bridge/outro/…
    bars: int = 8
    base_path: str = ""
    base_stem: str = STEM_UNASSIGNED
    base_start: float = 0.0          # seconds in the base source (original domain)
    base_end: float = 0.0
    overlays: List[SongOverlay] = field(default_factory=list)
    score: float = 0.0
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SongSection":
        d = dict(d)
        ovs = [SongOverlay.from_dict(o) for o in d.pop("overlays", [])]
        obj = cls(**{k: v for k, v in d.items()
                     if k in {f.name for f in dataclasses.fields(cls)} - {"overlays"}})
        obj.overlays = ovs
        return obj


@dataclass
class SongPlan:
    """Blueprint for a brand-new song built from the input tracks/stems."""

    target_bpm: float = 0.0
    anchor_path: str = ""            # track that set the tempo/key reference
    track_ratios: Dict[str, float] = field(default_factory=dict)   # path -> stretch
    track_pitches: Dict[str, float] = field(default_factory=dict)  # path -> semitones
    sections: List[SongSection] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SongPlan":
        d = dict(d)
        secs = [SongSection.from_dict(s) for s in d.pop("sections", [])]
        obj = cls(**{k: v for k, v in d.items()
                     if k in {f.name for f in dataclasses.fields(cls)} - {"sections"}})
        obj.sections = secs
        return obj


# ---------------------------------------------------------------------------
# Cover Track mode, the base song is a BLUEPRINT (structure, grid, harmony,
# energy); the render uses ONLY material from the reference tracks/stems.
# ---------------------------------------------------------------------------

@dataclass
class CoverSettings:
    """Settings for Cover Track mode."""

    block_bars: int = 8              # matching granularity along the blueprint
    min_bed_score: float = 0.35      # below this a block is 'simplified'
    layer_min_score: float = 0.5     # gate for extra stem layers
    max_layers: int = 2              # extra layers on top of the bed
    reuse_repeats: bool = True       # repeated labels reuse identical material
    match_vocal_phrases: bool = True # place vocal layers where the blueprint
                                     # is vocally active (chorus/drops and
                                     # high-energy phrases)
    crossfade_beats: int = 2         # seam length between stitched blocks

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)


@dataclass
class CoverBlock:
    """One stitched unit on the blueprint timeline."""

    start: float = 0.0               # seconds on the blueprint/new timeline
    end: float = 0.0
    bars: int = 8
    label: str = "section"
    energy: float = 0.5              # blueprint energy target (0..1)
    bed_path: str = ""               # reference supplying the musical bed
    bed_stem: str = STEM_UNASSIGNED
    bed_start: float = 0.0           # seconds in the reference (original)
    bed_end: float = 0.0
    bed_bars: int = 8                # bed window length (looped if < bars)
    score: float = 0.0
    simplified: bool = False         # material couldn't reproduce it cleanly
    reason: str = ""
    overlays: List[SongOverlay] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CoverBlock":
        d = dict(d)
        ovs = [SongOverlay.from_dict(o) for o in d.pop("overlays", [])]
        obj = cls(**{k: v for k, v in d.items()
                     if k in {f.name for f in dataclasses.fields(cls)} - {"overlays"}})
        obj.overlays = ovs
        return obj


@dataclass
class CoverPlan:
    """Blueprint-following arrangement built from reference material only."""

    blueprint_path: str = ""         # analyzed base song (never rendered)
    target_bpm: float = 0.0
    target_key: str = ""
    bar_period: float = 2.0          # seconds per bar on the new timeline
    ref_ratios: Dict[str, float] = field(default_factory=dict)
    ref_pitches: Dict[str, float] = field(default_factory=dict)
    blocks: List[CoverBlock] = field(default_factory=list)
    quality: float = 0.0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CoverPlan":
        d = dict(d)
        blocks = [CoverBlock.from_dict(b) for b in d.pop("blocks", [])]
        obj = cls(**{k: v for k, v in d.items()
                     if k in {f.name for f in dataclasses.fields(cls)} - {"blocks"}})
        obj.blocks = blocks
        return obj


# ---------------------------------------------------------------------------
# Remix mode, keep one main track's identity, enhance it with parts from
# other tracks/stems.  Separate from all other modes.
# ---------------------------------------------------------------------------

@dataclass
class RemixSettings:
    """Settings for Remix mode."""

    section_bars: int = 8            # enhancement placement granularity
    intensity: float = 0.6           # fraction of eligible sections enhanced
    enhance_verses: bool = False     # also enhance verses (not just hooks)
    min_score: float = 0.5           # vertical-compat gate for placements
    max_layers_strong: int = 2       # chorus/drop may stack up to N donors
    prefer_continuity: bool = True   # keep donor phrases temporally coherent
    whole_song: bool = True          # UVR6: parts spread over the whole song, tiles labeled by overlap
    repeat_choruses: bool = True     # UVR6: a later chorus gets the same part as the earlier one

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)


@dataclass
class RemixPlacement:
    """One donor element layered into the base track."""

    base_start: float = 0.0          # seconds in the base (original domain)
    base_end: float = 0.0
    bars: int = 8
    section_label: str = "section"   # base segment label being enhanced
    donor_path: str = ""
    donor_stem: str = STEM_UNASSIGNED
    donor_start: float = 0.0         # seconds in the donor (original domain)
    donor_end: float = 0.0
    score: float = 0.0
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RemixPlacement":
        return cls(**d)


@dataclass
class RemixPlan:
    """Blueprint of a remix: an intact base plus donor placements."""

    base_path: str = ""
    base_stem: str = STEM_UNASSIGNED
    target_bpm: float = 0.0
    donor_ratios: Dict[str, float] = field(default_factory=dict)
    donor_pitches: Dict[str, float] = field(default_factory=dict)
    placements: List[RemixPlacement] = field(default_factory=list)
    quality: float = 0.0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RemixPlan":
        d = dict(d)
        pls = [RemixPlacement.from_dict(p) for p in d.pop("placements", [])]
        obj = cls(**{k: v for k, v in d.items()
                     if k in {f.name for f in dataclasses.fields(cls)} - {"placements"}})
        obj.placements = pls
        return obj


@dataclass
class ExportMetadata:
    source_files: List[str] = field(default_factory=list)
    bpm_estimates: Dict[str, float] = field(default_factory=dict)
    key_estimates: Dict[str, str] = field(default_factory=dict)
    chosen_segments: List[Dict[str, Any]] = field(default_factory=list)
    stretch_ratios: Dict[str, float] = field(default_factory=dict)
    stretch_methods: Dict[str, str] = field(default_factory=dict)
    pitch_shifts: Dict[str, float] = field(default_factory=dict)
    transition_timings: List[Dict[str, Any]] = field(default_factory=list)
    render_settings: Dict[str, Any] = field(default_factory=dict)
    app_version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)
