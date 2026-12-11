"""Make a model's uvr.json with UVR6's own code (``UVR_CLI make-model-card``).

The model developer runs one command on their model and its config. UVR reads the files the way
Install Model does (nothing is run or loaded), takes the network, the stems and the sample rate from
the files and the config, measures each file's size and SHA-256, writes ``uvr.json``, reads that card
back with the same parser every UVR uses and checks it against the files the way an install does.
Then it says which files to upload.

The command does not test run the model. Install Model still loads every model once
before it is installed.

A card installs the config driven networks (MDX23C, the Roformers,
SCNet, Bandit and the community kinds). The other networks get a plain sentence.

No Qt. No process is started, no model is loaded.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from uvr6.models import model_card as M
from uvr6.translate import tr, tr_noop

REASONS = {
    "not_found": tr_noop("The file {name} wasn't found."),
    "refused": tr_noop("UVR won't load this model: {reason}"),
    "unreadable": tr_noop("UVR can't read this model: {reason}"),
    "which_network": tr_noop("UVR can't tell which network this model is. Add its yaml config, or name the network with --network."),
    "not_this_network": tr_noop("This model isn't a {network} model."),
    "later": tr_noop("Cards for this kind of model come in the next UVR update. It installs with Install Model, Manual, for now."),
    "needs_config": tr_noop("This model needs its yaml config. Add it after the model file."),
    "bad_config": tr_noop("The config doesn't fit this model: {reason}"),
    "bad_name": tr_noop("The file name {name} can't go in a card: {reason}. Rename the file and try again."),
    "bad_text": tr_noop("The {what} can't go in a card: {reason}"),
    "card_refused": tr_noop("The card UVR wrote didn't pass its own check: {reason}. Please tell UVR's developer."),
    "add_to": tr_noop("The card {name} you asked to add to can't be read: {reason}"),
}


class BuildError(Exception):
    def __init__(self, code: str, **values):
        self.code = code
        text = tr(REASONS[code])
        self.message = text.format(**values) if values else text
        super().__init__(self.message)


@dataclass
class BuildResult:
    card_path: Path
    upload: list                              # the files to upload, in order (the model, its config, uvr.json)
    model: M.CardModel
    notes: list = field(default_factory=list)


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _file_entry(path: Path, role: str) -> dict:
    problem = M.file_name_problem(path.name)
    if problem:
        raise BuildError("bad_name", name=path.name, reason=problem)
    return {"name": path.name, "role": role, "size": path.stat().st_size, "sha256": sha256_of(path)}


def _text(value: str, what: str) -> str:
    value = str(value or "").strip()
    problem = M.text_problem(value) or M.reserved_word(value)
    if problem:
        raise BuildError("bad_text", what=what, reason=problem)
    return value


def _model_id(name: str) -> str:
    import re

    slug = re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-._")
    return (slug or "model")[:64].ljust(2, "0")


def config_stems(config_path: Path) -> list:
    """The stems a config driven model writes, by UVR's names (``variants.canonical_stem``)."""
    import yaml

    from uvr6.inference.variants import canonical_stem
    from uvr6.models.metadata import _YAML_LOADER

    with open(config_path, "r", encoding="utf-8") as fh:
        data = yaml.load(fh, Loader=_YAML_LOADER) or {}
    training = data.get("training") or {}
    instruments = list(training.get("instruments") or [])
    target = training.get("target_instrument")
    names = [target] if target else instruments
    if target and len(instruments) == 2:
        names = instruments
    return [canonical_stem(n, instruments) for n in names if n]


def config_rate(config_path: Path) -> int | None:
    from uvr6.models.hf_install import _config_rate

    return _config_rate(Path(config_path))


def _config_of_another_kind(kind: str, config_path: Path) -> str:
    """"" unless the config clearly belongs to another network. The installer's config check has no
    marker for some kinds (MDX23C), so a Roformer config passes for them. Install Model catches that
    when it loads the model, but this builder loads nothing, so it asks the other way round: does a
    kind with a marker of its own recognize this config as its own?"""
    from uvr6.models import installer as I

    if I.KINDS.get(kind) is not None and I.KINDS[kind].config_marker:
        return ""
    for other, spec in I.KINDS.items():
        if other == kind or not spec.config_marker or not I.kind_needs_config(other):
            continue
        if not I.check_config(other, str(config_path)):
            return tr("The config is for a {other} model, not {kind}.").format(other=other, kind=kind)
    return ""


def decide_network(model_path: Path, config_path: Path | None, network: str | None, metadata) -> tuple:
    """The network of the model, read by the installer, and the inspection. Raises BuildError."""
    from uvr6.models import installer as I

    if not model_path.is_file():
        raise BuildError("not_found", name=model_path.name)
    refused = I.scan_refusal(str(model_path))
    if refused:
        raise BuildError("refused", reason=refused)
    info = I.inspect(str(model_path), metadata)
    if info.error:
        raise BuildError("unreadable", reason=info.error)
    candidates = [info.kind] if info.kind else list(info.candidates)
    if network:
        if candidates and network not in candidates:
            raise BuildError("not_this_network", network=network)
        kind = network
    elif len(candidates) == 1:
        kind = candidates[0]
    elif config_path is not None:
        fitting = [k for k in candidates if I.kind_needs_config(k) and not I.check_config(k, str(config_path))]
        if len(fitting) != 1:
            raise BuildError("which_network")
        kind = fitting[0]
    else:
        raise BuildError("which_network")
    return kind, info


def make_card(model_path, config_path=None, *, name: str, author: str, license: str, network: str | None = None,
              is_karaoke: bool = False, links: dict | None = None, out: Path | None = None, add_to: Path | None = None,
              made_with: str = "") -> BuildResult:
    """Everything ``UVR_CLI make-model-card`` does. Raises BuildError with one plain sentence."""
    from uvr6.models import installer as I
    from uvr6.models.metadata import MetadataTables
    from uvr6.models.registry import ModelRegistry
    from uvr6.paths import AppPaths

    model_path = Path(model_path).resolve()
    config_path = Path(config_path).resolve() if config_path else None
    if config_path is not None and not config_path.is_file():
        raise BuildError("not_found", name=config_path.name)
    name = _text(name, tr("model name"))
    author = _text(author, tr("author"))
    license = _text(license or "Unknown", tr("license"))

    work = Path(tempfile.mkdtemp(prefix="uvr_card_"))
    try:
        paths = AppPaths(user_data_dir=work / "user", models_dir=work / "models")
        paths.ensure_dirs()
        registry, metadata = ModelRegistry(paths), MetadataTables(paths)
        kind, info = decide_network(model_path, config_path, network, metadata)
        group = M.uvr_tables().groups.get(kind)
        if group not in M.INSTALLABLE_GROUPS:
            raise BuildError("later")
        if I.kind_needs_config(kind):
            if config_path is None:
                raise BuildError("needs_config")
            problem = I.check_config(kind, str(config_path)) or _config_of_another_kind(kind, config_path)
            if problem:
                raise BuildError("bad_config", reason=problem)
        files = [_file_entry(model_path, "model")]
        if config_path is not None:
            files.append(_file_entry(config_path, "config"))
        entry = {"id": _model_id(name), "name": name, "author": author, "license": license, "network": kind,
                 "settings": {"is_karaoke": True} if is_karaoke else {}, "files": files}
        if config_path is not None:
            stems = config_stems(config_path)
            if stems:
                entry["stems"] = stems
            rate = config_rate(config_path)
            if rate and rate != M.DEFAULT_SAMPLE_RATE:
                entry["sample_rate"] = rate
        if links:
            entry["links"] = {k: v for k, v in links.items() if v}

        # the card as every UVR will read it
        models = [entry]
        if add_to is not None and Path(add_to).is_file():
            try:
                old = json.loads(Path(add_to).read_bytes())
                M.parse_card(Path(add_to).read_bytes())
            except (ValueError, M.CardRefused) as e:
                raise BuildError("add_to", name=Path(add_to).name, reason=getattr(e, "message", str(e))) from None
            models = [m for m in old.get("models", []) if m.get("id") != entry["id"]] + [entry]
        data = {"uvr_json": M.VERSION}
        if made_with:
            data["made_with"] = made_with
        data["models"] = models
        raw = (json.dumps(data, indent=2, ensure_ascii=True) + "\n").encode("ascii")
        try:
            card = M.parse_card(raw)
        except M.CardRefused as refusal:
            raise BuildError("card_refused", reason=refusal.message) from None
        model = card.model(entry["id"])

        # read back the way a user's UVR reads it: the files are inspected (never run) and must
        # agree with the card
        from uvr6.models import hf_install as H

        private = work / "page"
        private.mkdir()
        local = {}
        for f in model.files:
            src = model_path if f.role == "model" else config_path
            shutil.copy2(src, private / f.name)
            local[f.name] = private / f.name
        try:
            H.prepare(H.Downloaded(folder=private, model=model, files=local), registry, metadata, paths)
        except H.HFInstallError as e:
            raise BuildError("card_refused", reason=e.message) from None
        notes = []

        target = Path(out) if out is not None else model_path.parent / M.CARD_NAME
        if target.name != M.CARD_NAME:
            target = target / M.CARD_NAME
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".uvr-writing")
        tmp.write_bytes(raw)
        os.replace(tmp, target)
        upload = [model_path] + ([config_path] if config_path is not None else []) + [target]
        return BuildResult(card_path=target, upload=upload, model=model, notes=notes)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def upload_text(result: BuildResult) -> str:
    """What the command prints at the end."""
    lines = [tr("Your uvr.json is written and checked."), ""]
    lines.append(tr("Upload these {n} files to your model's Hugging Face page, all in the same folder:").format(n=len(result.upload)))
    lines.append("")
    for path in result.upload:
        if path.name == M.CARD_NAME:
            lines.append(f"    {path.name}      " + tr("(written to {path})").format(path=str(path)))
        else:
            lines.append(f"    {path.name}")
    lines.append("")
    lines.append(tr("Then paste your page's link into UVR: Install Model, From Hugging Face. Try it once yourself before you share it."))
    lines.extend(result.notes)
    return "\n".join(lines)


__all__ = ["BuildError", "BuildResult", "make_card", "upload_text", "decide_network", "config_stems"]
