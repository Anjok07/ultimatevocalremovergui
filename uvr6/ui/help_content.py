"""Content of the Help window: the Guide, Credits, Resources and License.

No widgets here. The Guide is built from the help registry
(``uvr6.ui.help_topics``): its sections are the tasks a musician comes
with (Getting Started, Separation, Choosing Models, Output Stems,
Ensemble, Audio Tools, Align Inputs, Key & Tempo Match, Input Manager
and Ranges, Finished Results, Output Levels and Files, Download Center,
Performance, Troubleshooting, Advanced Model Settings) and every entry is
a topic's detailed text, the long form of the tooltip the same control
shows. Each entry knows which Settings Guide page holds its option so the
window can offer an "Open in Settings" link. Everything visible goes
through ``tr`` when the content is built, so build it after the
translator is installed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from uvr6 import constants as c
from uvr6.ui import help_topics as H
from uvr6.ui import strings as S
from uvr6.ui.i18n import tr
from uvr6.version import PATCH, VERSION

# the section keys, kept by name for the windows
SECTION_GETTING_STARTED = H.SECTION_GETTING_STARTED
SECTION_SEPARATION = H.SECTION_SEPARATION
SECTION_MODELS = H.SECTION_MODELS
SECTION_STEMS = H.SECTION_STEMS
SECTION_ENSEMBLE = H.SECTION_ENSEMBLE
SECTION_AUDIO_TOOLS = H.SECTION_AUDIO_TOOLS
SECTION_ALIGN = H.SECTION_ALIGN
SECTION_KEY_TEMPO = H.SECTION_KEY_TEMPO
SECTION_INPUTS = H.SECTION_INPUTS
SECTION_RESULTS = H.SECTION_RESULTS
SECTION_LEVELS = H.SECTION_LEVELS
SECTION_DOWNLOADS = H.SECTION_DOWNLOADS
SECTION_PERFORMANCE = H.SECTION_PERFORMANCE
SECTION_TROUBLESHOOTING = H.SECTION_TROUBLESHOOTING
SECTION_ADVANCED = H.SECTION_ADVANCED
# aliases for the family pages, which live under Advanced Model Settings
SECTION_VR = SECTION_ADVANCED
SECTION_MDX = SECTION_ADVANCED
SECTION_DEMUCS = SECTION_ADVANCED
SECTION_SECONDARY = SECTION_ADVANCED
SECTION_OUTPUT = SECTION_LEVELS


def SECTION_KEYS() -> list[str]:  # noqa: N802  (a function: a future family may add a section at import time)
    return H.section_keys()


@dataclass
class HelpEntry:
    """One option or topic: its name, the help text, and where the option lives."""

    title: str
    text: str
    settings_page: str | None = None
    keywords: tuple[str, ...] = ()
    key: str = ""                      # the help topic key


@dataclass
class HelpSection:
    key: str
    title: str
    intro: str
    entries: list[HelpEntry] = field(default_factory=list)


@dataclass
class Resource:
    title: str
    url: str
    description: str


@dataclass
class Credit:
    name: str
    message: str = ""
    url: str | None = None


@dataclass
class CreditGroup:
    title: str
    credits: list[Credit] = field(default_factory=list)


# ---------------------------------------------------------------- the guide

# A guide text is plain text with two conventions, so a long entry reads as a list instead of one
# block: a line that starts with "- " is a bullet, a line that starts with "1. " (any number) is a
# numbered step. Every other line is a paragraph. The lines are separated by a newline.
BLOCK_PARAGRAPH = "p"
BLOCK_BULLETS = "ul"
BLOCK_STEPS = "ol"
_BULLET = "- "
_STEP = re.compile(r"^\d+\. ")


def text_blocks(text: str) -> list[tuple[str, list[str]]]:
    """A guide text as blocks, in order: (BLOCK_PARAGRAPH, [the line]), (BLOCK_BULLETS, [the items])
    or (BLOCK_STEPS, [the items]). The markers are not part of the items. Empty lines are dropped."""
    blocks: list[tuple[str, list[str]]] = []
    for line in (text or "").split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith(_BULLET):
            kind, item = BLOCK_BULLETS, line[len(_BULLET):].strip()
        elif _STEP.match(line):
            kind, item = BLOCK_STEPS, _STEP.sub("", line, count=1).strip()
        else:
            blocks.append((BLOCK_PARAGRAPH, [line]))
            continue
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1].append(item)
        else:
            blocks.append((kind, [item]))
    return blocks


def text_lines(text: str) -> list[str]:
    """Every paragraph and list item of a guide text without its marker, in order (what the
    Help window shows as text, block by block)."""
    return [line for _kind, lines in text_blocks(text) for line in lines]



def entry_for(topic: H.HelpTopic) -> HelpEntry:
    """A guide entry from a topic, translated now."""
    return HelpEntry(tr(topic.title), tr(topic.guide_text), topic.settings_page, topic.keywords, key=topic.key)


def guide_sections() -> list[HelpSection]:
    """The Guide, section by section, built from the registry and the current translation."""
    sections = []
    for key, title, intro in H.SECTIONS:
        entries = [entry_for(t) for t in H.topics_in(key)]
        if entries:
            sections.append(HelpSection(key, tr(title), tr(intro), entries))
    return sections


def entry_titles() -> dict[str, str]:
    """topic key -> the translated guide title (for deep links from the window)."""
    return {t.key: tr(t.title) for t in H.all_topics()}


def search(query: str, sections: list[HelpSection] | None = None) -> list[tuple[HelpSection, HelpEntry]]:
    """Entries whose title, text or keywords contain every word of ``query``, case insensitively."""
    words = [w for w in query.casefold().split() if w]
    if not words:
        return []
    found = []
    for section in sections if sections is not None else guide_sections():
        for entry in section.entries:
            haystack = "\n".join((entry.title, entry.text, " ".join(entry.keywords), entry.key)).casefold()
            if all(word in haystack for word in words):
                found.append((section, entry))
    return found


# ---------------------------------------------------------------- resources, credits, license


def resources() -> list[Resource]:
    """UVR5's Resources tab, verbatim."""
    return [
        Resource(tr(S.RESOURCE_GITHUB_TITLE), c.UVR_GITHUB_LINK, tr(S.RESOURCE_GITHUB_TEXT)),
        Resource(tr(S.RESOURCE_XMINUS_TITLE), c.XMINUS_LINK, tr(S.RESOURCE_XMINUS_TEXT)),
        Resource(tr(S.RESOURCE_MVSEP_TITLE), c.MVSEP_LEADERBOARD_LINK, tr(S.RESOURCE_MVSEP_TEXT)),
        Resource(tr(S.RESOURCE_FFMPEG_TITLE), c.FFMPEG_INSTALL_LINK, tr(S.RESOURCE_FFMPEG_TEXT)),
        Resource(tr(S.RESOURCE_RUBBERBAND_TITLE), c.RUBBERBAND_LINK, tr(S.RESOURCE_RUBBERBAND_TEXT)),
        Resource(tr(S.RESOURCE_MATCHERING_TITLE), c.MATCHERING_LINK, tr(S.RESOURCE_MATCHERING_TEXT)),
        Resource(tr(S.RESOURCE_BMAC_TITLE), c.DONATE_LINK_BMAC, tr(S.RESOURCE_BMAC_TEXT)),
    ]


def credits() -> list[CreditGroup]:
    """UVR5's Credits tab: the core developers and the special thanks. Model and network creators
    are credited with their models in the Download Center, not here. The
    networks stay listed with their licenses on the license page (``third_party``)."""
    return _uvr5_credits()


def _uvr5_credits() -> list[CreditGroup]:
    return [
        CreditGroup(tr(S.CORE_UVR_DEVELOPERS_TEXT), [Credit(S.CREDIT_ANJOK07_NAME), Credit(S.CREDIT_AUFR33_NAME)]),
        CreditGroup(tr(S.SPECIAL_THANKS_TEXT), [
            Credit(S.CREDIT_TSURUMESO_NAME, tr(S.CREDIT_TSURUMESO_TEXT), c.VOCAL_REMOVER_LINK),
            Credit(S.CREDIT_KUIELAB_NAME, tr(S.CREDIT_KUIELAB_TEXT), c.KUIELAB_LINK),
            Credit(S.CREDIT_DEMUCS_NAME, tr(S.CREDIT_DEMUCS_TEXT), c.DEMUCS_LINK),
            Credit(S.CREDIT_BAS_CURTIZ_NAME, tr(S.CREDIT_BAS_CURTIZ_TEXT)),
            Credit(S.CREDIT_DILANBOSKAN_NAME, tr(S.CREDIT_DILANBOSKAN_TEXT)),
            Credit(tr(S.CREDIT_COMMUNITIES_NAME), tr(S.CREDIT_COMMUNITIES_TEXT)),
        ]),
    ]


def third_party() -> dict:
    """What UVR is built on: {"libraries": [...], "programs": [...], "networks": [...]}, each entry
    a dict with name, license, author and url (uvr6/data/third_party.json, written by
    tools/licenses/build_third_party.py). Empty lists when the file cannot be read: the page then
    shows the license without them."""
    import json
    from pathlib import Path

    empty = {"libraries": [], "programs": [], "networks": []}
    try:
        data = json.loads((Path(__file__).resolve().parents[1] / "data" / "third_party.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty
    if not isinstance(data, dict):
        return empty
    out = {}
    for key in empty:
        rows = data.get(key)
        out[key] = [dict(row) for row in rows if isinstance(row, dict) and row.get("name")] if isinstance(rows, list) else []
    return out


def license_text(version: str = VERSION, patch: str = PATCH) -> str:
    """UVR5's LICENSE_TEXT(version, patch) with this build's version and patch."""
    return tr(S.LICENSE_TEXT).format(version, patch, tr(S.LICENSE_OS_SPECIFIC_TEXT))
