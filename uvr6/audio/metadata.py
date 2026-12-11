"""Source metadata carried to the outputs.

With "Preserve source metadata" on (Settings > Output, the default) every final file UVR writes
takes the descriptive tags of the file it came from: title, artist, album, album artist, genre,
date, track and disc numbers, composer, and the cover art. The title is adjusted to say what
the file is: "Song Name" becomes "Song Name (Vocals)" for a stem, "(Aligned)", "(Matched)",
"(Key and Tempo Matched)" for a tool's output, named after the stem label UVR already uses.

Only that list is copied. Everything derived from the source's own audio is left behind on
purpose, because it would be wrong for the new file: ReplayGain and R128 loudness, peak and
gain measurements, encoder names and delays, iTunes normalization, ISRCs, MusicBrainz and
other identifiers that would claim the stem is the original master, comments and lyrics.

Reading goes through ffprobe when FFmpeg is installed (one call per source, cached), which
understands MP3, FLAC, WAV, M4A, OGG and the rest alike and names the tags the same way for
all of them, with the cover art extracted by ffmpeg; without FFmpeg, libsndfile's own strings
(WAV INFO, FLAC comments, MP3 ID3) give the text tags and no art. Writing is per format:

    WAV   RIFF INFO strings through libsndfile as the file is written (title, artist, album,
          date, genre, track: what INFO has fields for; album artist, disc and composer have none)
    FLAC  a VORBIS_COMMENT block with every field and a PICTURE block, written into the file's
          metadata blocks after libsndfile closed it
    MP3   ID3v2.3 text frames and an APIC frame, written by FFmpeg as it encodes

All of it happens on the writer's temporary file before it is moved into place, so a metadata
failure leaves a file without tags and never touches a destination that already exists.
"""
from __future__ import annotations

import json
import logging
import os
import struct
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field

from uvr6.platform import find_binary, find_ffmpeg, subprocess_no_window_flags

log = logging.getLogger(__name__)

# the tags that travel, in the names ffprobe and FFmpeg use
PRESERVED_TAGS = ("title", "artist", "album", "album_artist", "genre", "date", "track", "disc", "composer")
# other spellings the same tags go by in files (Vorbis comments, older ID3 mappings, libsndfile)
TAG_ALIASES = {
    "albumartist": "album_artist", "album artist": "album_artist", "band": "album_artist", "tpe2": "album_artist",
    "tracknumber": "track", "tracknum": "track", "trck": "track", "discnumber": "disc", "disctotal": None, "tpos": "disc",
    "year": "date", "tyer": "date", "tdrc": "date", "originaldate": None, "writer": "composer", "tcom": "composer",
    "tit2": "title", "tpe1": "artist", "talb": "album", "tcon": "genre",
}
# what is never copied, by prefix (for reference: the allowlist above already keeps them out)
STALE_TAG_PREFIXES = ("replaygain", "r128", "itun", "peak", "loudness", "gain", "encoder", "encoded_by", "lame",
                      "isrc", "musicbrainz", "acoustid", "barcode", "catalog", "comment", "lyrics", "copyright",
                      "major_brand", "minor_version", "compatible_brands", "handler_name", "vendor_id")
VORBIS_NAMES = {"title": "TITLE", "artist": "ARTIST", "album": "ALBUM", "album_artist": "ALBUMARTIST", "genre": "GENRE",
                "date": "DATE", "track": "TRACKNUMBER", "disc": "DISCNUMBER", "composer": "COMPOSER"}
RIFF_NAMES = {"title": "title", "artist": "artist", "album": "album", "date": "date", "genre": "genre", "track": "tracknumber"}
MAX_PICTURE_BYTES = 16 * 1024 * 1024
PROBE_TIMEOUT = 30


@dataclass
class Picture:
    mime: str
    data: bytes = field(repr=False)
    width: int = 0
    height: int = 0
    depth: int = 0

    @classmethod
    def from_bytes(cls, data: bytes) -> "Picture | None":
        """A JPEG or PNG (the two every player shows), measured. None for anything else."""
        if not data or len(data) > MAX_PICTURE_BYTES:
            return None
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            width = height = depth = 0
            if len(data) >= 29 and data[12:16] == b"IHDR":
                width, height = struct.unpack(">II", data[16:24])
                bit_depth, colour = data[24], data[25]
                channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(colour, 3)
                depth = bit_depth * channels
            return cls("image/png", data, width, height, depth)
        if data[:3] == b"\xff\xd8\xff":
            width, height, depth = _jpeg_size(data)
            return cls("image/jpeg", data, width, height, depth)
        return None

    @property
    def extension(self) -> str:
        return ".png" if self.mime == "image/png" else ".jpg"


def _jpeg_size(data: bytes) -> tuple[int, int, int]:
    """Width, height and bits per pixel from the first SOF marker, zeros when not found."""
    i = 2
    n = len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if i + 4 > n:
            break
        length = struct.unpack(">H", data[i + 2:i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if i + 10 <= n:
                precision = data[i + 4]
                height, width = struct.unpack(">HH", data[i + 5:i + 9])
                components = data[i + 9]
                return int(width), int(height), int(precision * components)
            break
        i += 2 + length
    return 0, 0, 0


@dataclass
class TagSet:
    """The tags of one file, limited to PRESERVED_TAGS, plus its cover art."""
    fields: dict[str, str] = field(default_factory=dict)
    picture: Picture | None = None

    def get(self, key: str, default: str = "") -> str:
        return self.fields.get(key, default)

    @property
    def title(self) -> str:
        return self.fields.get("title", "")

    def is_empty(self) -> bool:
        return not self.fields and self.picture is None

    def with_title(self, title: str) -> "TagSet":
        fields = dict(self.fields)
        if title:
            fields["title"] = title
        else:
            fields.pop("title", None)
        return TagSet(fields, self.picture)

    def set(self, key: str, value) -> None:
        """Keep a tag under its canonical name, when it is one of the preserved ones and has a value."""
        name = key.strip().lower()
        if name in TAG_ALIASES:
            alias = TAG_ALIASES[name]
            if alias is None:
                return
            name = alias
        if name not in PRESERVED_TAGS:
            return
        text = str(value).strip() if value is not None else ""
        if text and name not in self.fields:
            self.fields[name] = text

    def ffmpeg_arguments(self) -> list[str]:
        """``-metadata key=value`` for each field, in a fixed order."""
        args: list[str] = []
        for key in PRESERVED_TAGS:
            value = self.fields.get(key)
            if value:
                args += ["-metadata", f"{key}={value}"]
        return args

    def vorbis_comments(self) -> list[tuple[str, str]]:
        return [(VORBIS_NAMES[key], self.fields[key]) for key in PRESERVED_TAGS if self.fields.get(key)]

    def riff_strings(self) -> dict[str, str]:
        """The fields a WAV INFO chunk has a place for, as libsndfile names them."""
        return {RIFF_NAMES[key]: self.fields[key] for key in RIFF_NAMES if self.fields.get(key)}

    def describe(self) -> str:
        parts = [f"{key}={self.fields[key]}" for key in PRESERVED_TAGS if self.fields.get(key)]
        if self.picture is not None:
            parts.append(f"art {self.picture.mime} {len(self.picture.data)} bytes")
        return ", ".join(parts)


# --- reading ------------------------------------------------------------------------------------------
def find_ffprobe() -> str | None:
    probe = find_binary("ffprobe")
    if probe:
        return probe
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        candidate = os.path.join(os.path.dirname(ffmpeg), "ffprobe" + (".exe" if ffmpeg.lower().endswith(".exe") else ""))
        if os.path.isfile(candidate):
            return candidate
    return None


_cache: dict[tuple[str, int, int, bool], TagSet] = {}
_cache_lock = threading.Lock()      # the finisher reads tags ahead on a thread
_CACHE_LIMIT = 64
CACHE_PICTURE_BYTES = 32 * 1024 * 1024   # the cover art the cache keeps in all: the oldest covers go first, their text stays


def read_tags(path: str, picture: bool = True) -> TagSet:
    """The preserved tags of ``path`` (empty when it has none, or cannot be read). Cached by the
    file's size and modification time, so the stems of one source read it once."""
    path = str(path)
    try:
        stat = os.stat(path)
    except OSError:
        return TagSet()
    key = (os.path.abspath(path), int(stat.st_size), int(stat.st_mtime_ns), bool(picture))
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached
    try:
        tags = _read_with_ffprobe(path, picture)
        if tags is None:
            tags = _read_with_soundfile(path)
    except Exception as e:     # a tag is never worth a failed output
        log.debug("could not read the tags of %s: %s", path, e)
        tags = TagSet()
    _remember(key, tags)
    return tags


def _remember(key: tuple, tags: TagSet) -> None:
    """Keep ``tags`` under ``key``: at most ``_CACHE_LIMIT`` entries, and at most
    ``CACHE_PICTURE_BYTES`` of cover art among them. Beyond that the oldest entries lose their
    picture first (a batch of tagged files would otherwise keep every cover for the life of the
    process): their text tags stay, under the key of a read without a picture, and a later read
    with the picture reads the file again. The newest entry keeps its picture."""
    with _cache_lock:
        if len(_cache) >= _CACHE_LIMIT:
            _cache.pop(next(iter(_cache)))
        _cache[key] = tags
        total = sum(len(t.picture.data) for t in _cache.values() if t.picture is not None)
        for old_key, old in list(_cache.items()):
            if total <= CACHE_PICTURE_BYTES:
                break
            if old_key == key or old.picture is None:
                continue
            total -= len(old.picture.data)
            del _cache[old_key]
            text_key = old_key[:3] + (False,)
            if text_key not in _cache:
                _cache[text_key] = TagSet(dict(old.fields), None)


def _read_with_ffprobe(path: str, picture: bool) -> TagSet | None:
    probe = find_ffprobe()
    if not probe:
        return None
    # ffprobe writes UTF-8 whatever the system's code page is, so its output is decoded as UTF-8
    # and not as the default Windows ANSI code page, which would garble accented names.
    done = subprocess.run([probe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=PROBE_TIMEOUT,
                          creationflags=subprocess_no_window_flags())
    if done.returncode != 0 or not done.stdout:
        return TagSet()
    info = json.loads(done.stdout)
    tags = TagSet()
    for key, value in (info.get("format", {}).get("tags") or {}).items():
        tags.set(key, value)
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "audio":
            for key, value in (stream.get("tags") or {}).items():
                tags.set(key, value)      # a tag the container keeps on the stream (OGG, some MKA)
    if picture:
        for stream in info.get("streams", []):
            if stream.get("codec_type") == "video" and (stream.get("disposition") or {}).get("attached_pic"):
                tags.picture = _extract_picture(path, int(stream.get("index", 0)))
                if tags.picture is not None:
                    break
    return tags


def _extract_picture(path: str, stream_index: int) -> Picture | None:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    done = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", path, "-map", f"0:{stream_index}", "-c", "copy",
                           "-frames:v", "1", "-f", "image2pipe", "-"], capture_output=True, timeout=PROBE_TIMEOUT,
                          creationflags=subprocess_no_window_flags())
    if done.returncode != 0:
        return None
    return Picture.from_bytes(done.stdout)


def _read_with_soundfile(path: str) -> TagSet:
    import soundfile as sf

    tags = TagSet()
    try:
        with sf.SoundFile(path) as handle:
            for name in ("title", "artist", "album", "date", "genre", "tracknumber"):
                try:
                    value = getattr(handle, name)
                except Exception:
                    value = ""
                if value:
                    tags.set(name, value)
    except Exception as e:
        log.debug("libsndfile could not read the tags of %s: %s", path, e)
    return tags


def derived_title(source: TagSet, source_path: str, label: str) -> str:
    """'Song Name (Vocals)': the source's title (or its file name) and what this output is."""
    base = source.title or os.path.splitext(os.path.basename(str(source_path)))[0]
    label = (label or "").strip()
    if not base:
        return label
    return f"{base} ({label})" if label and not base.endswith(f"({label})") else base


def output_tags(source_path: str, label: str = "", picture: bool = True) -> TagSet:
    """The tags an output made from ``source_path`` should carry, its title saying what it is."""
    if not source_path:
        return TagSet()
    source = read_tags(source_path, picture=picture)
    title = derived_title(source, source_path, label)
    return source.with_title(title)


# --- writing: WAV ---------------------------------------------------------------------------------------
def apply_riff_strings(handle, tags: TagSet | None) -> None:
    """Set the INFO strings on an open libsndfile writer (before or while the data is written)."""
    if tags is None:
        return
    for name, value in tags.riff_strings().items():
        try:
            setattr(handle, name, value)
        except Exception as e:      # an odd string is no reason to lose the file
            log.debug("could not set the WAV %s string: %s", name, e)


# --- writing: FLAC --------------------------------------------------------------------------------------
_FLAC_STREAMINFO, _FLAC_PADDING, _FLAC_VORBIS, _FLAC_PICTURE = 0, 1, 4, 6


def _vorbis_block(comments: list[tuple[str, str]], vendor: bytes) -> bytes:
    out = struct.pack("<I", len(vendor)) + vendor + struct.pack("<I", len(comments))
    for key, value in comments:
        entry = f"{key}={value}".encode("utf-8")
        out += struct.pack("<I", len(entry)) + entry
    return out


def _picture_block(picture: Picture) -> bytes:
    mime = picture.mime.encode("ascii")
    description = b""
    return (struct.pack(">I", 3) + struct.pack(">I", len(mime)) + mime + struct.pack(">I", len(description)) + description
            + struct.pack(">IIII", picture.width, picture.height, picture.depth, 0)
            + struct.pack(">I", len(picture.data)) + picture.data)


def write_flac_tags(path: str, tags: TagSet | None) -> bool:
    """Put ``tags`` into a finished FLAC file: its VORBIS_COMMENT block is replaced, a PICTURE block
    added, the other blocks and every frame kept. The file is rewritten beside itself and swapped
    in when complete. Returns whether anything was written."""
    if tags is None or tags.is_empty():
        return False
    path = str(path)
    with open(path, "rb") as source:
        if source.read(4) != b"fLaC":
            return False
        blocks: list[tuple[int, bytes]] = []
        vendor = b"UVR6"
        while True:
            header = source.read(4)
            if len(header) < 4:
                return False
            last = bool(header[0] & 0x80)
            kind = header[0] & 0x7F
            length = int.from_bytes(header[1:4], "big")
            body = source.read(length)
            if len(body) < length:
                return False
            if kind == _FLAC_VORBIS:
                if len(body) >= 4:
                    vendor_length = struct.unpack("<I", body[:4])[0]
                    vendor = body[4:4 + vendor_length] or vendor
            elif kind not in (_FLAC_PADDING, _FLAC_PICTURE):
                blocks.append((kind, body))
            if last:
                break
        frames_start = source.tell()
        comments = tags.vorbis_comments()
        if comments:
            blocks.append((_FLAC_VORBIS, _vorbis_block(comments, vendor)))
        if tags.picture is not None:
            blocks.append((_FLAC_PICTURE, _picture_block(tags.picture)))
        folder = os.path.dirname(path) or "."
        fd, temp = tempfile.mkstemp(prefix=".uvr-tags-", suffix=".flac", dir=folder)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(b"fLaC")
                for index, (kind, body) in enumerate(blocks):
                    flag = 0x80 if index == len(blocks) - 1 else 0
                    out.write(bytes([flag | kind]) + len(body).to_bytes(3, "big") + body)
                source.seek(frames_start)
                while True:
                    chunk = source.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
        except BaseException:
            try:
                os.remove(temp)
            except OSError:
                pass
            raise
    os.replace(temp, path)
    return True


def read_flac_tags(path: str) -> TagSet:
    """The VORBIS_COMMENT fields and the first PICTURE of a FLAC file."""
    tags = TagSet()
    with open(path, "rb") as source:
        if source.read(4) != b"fLaC":
            return tags
        while True:
            header = source.read(4)
            if len(header) < 4:
                break
            kind = header[0] & 0x7F
            length = int.from_bytes(header[1:4], "big")
            body = source.read(length)
            if kind == _FLAC_VORBIS and len(body) >= 8:
                vendor_length = struct.unpack("<I", body[:4])[0]
                pos = 4 + vendor_length
                count = struct.unpack("<I", body[pos:pos + 4])[0]
                pos += 4
                for _ in range(count):
                    entry_length = struct.unpack("<I", body[pos:pos + 4])[0]
                    entry = body[pos + 4:pos + 4 + entry_length].decode("utf-8", errors="replace")
                    pos += 4 + entry_length
                    if "=" in entry:
                        key, value = entry.split("=", 1)
                        tags.set(key, value)
            elif kind == _FLAC_PICTURE and tags.picture is None and len(body) >= 32:
                pos = 4
                mime_length = struct.unpack(">I", body[pos:pos + 4])[0]
                mime = body[pos + 4:pos + 4 + mime_length].decode("ascii", errors="replace")
                pos += 4 + mime_length
                description_length = struct.unpack(">I", body[pos:pos + 4])[0]
                pos += 4 + description_length
                width, height, depth, _colours = struct.unpack(">IIII", body[pos:pos + 16])
                pos += 16
                data_length = struct.unpack(">I", body[pos:pos + 4])[0]
                data = body[pos + 4:pos + 4 + data_length]
                tags.picture = Picture(mime, data, width, height, depth)
            if header[0] & 0x80:
                break
    return tags


# --- writing: MP3 (FFmpeg) ------------------------------------------------------------------------------
def picture_temp_file(picture: Picture, beside: str) -> str:
    """The cover art as a file FFmpeg can read, beside ``beside``. The caller removes it."""
    folder = os.path.dirname(str(beside)) or "."
    fd, temp = tempfile.mkstemp(prefix=".uvr-art-", suffix=picture.extension, dir=folder)
    with os.fdopen(fd, "wb") as out:
        out.write(picture.data)
    return temp


def mp3_tag_arguments(tags: TagSet | None, picture_path: str | None) -> tuple[list[str], list[str]]:
    """(the extra input arguments, the mapping and metadata arguments) for an FFmpeg MP3 encode:
    ID3v2.3 text frames and, with a picture file, an APIC frame from a copied attached picture."""
    if tags is None or tags.is_empty():
        return [], []
    inputs: list[str] = []
    options: list[str] = ["-map_metadata", "-1", "-id3v2_version", "3"]
    if picture_path:
        inputs = ["-i", picture_path]
        options += ["-map", "0:a", "-map", "1:v", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
    options += tags.ffmpeg_arguments()
    return inputs, options


def forget_cache() -> None:
    with _cache_lock:
        _cache.clear()


__all__ = ["PRESERVED_TAGS", "STALE_TAG_PREFIXES", "TAG_ALIASES", "Picture", "TagSet", "read_tags", "output_tags",
           "derived_title", "apply_riff_strings", "write_flac_tags", "read_flac_tags", "picture_temp_file",
           "mp3_tag_arguments", "find_ffprobe", "forget_cache", "MAX_PICTURE_BYTES", "CACHE_PICTURE_BYTES"]
