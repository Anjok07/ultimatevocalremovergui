"""Write the parity statuses into the model compatibility audit document from the records.

    python -m tools.parity.audit_update

For every row the case table covers, the summary table's status cell becomes the record's status
(the CPU record decides; a CUDA record adds its numbers) and the row's entry gets a
parity block (``BLOCK_START``) with the reference, the revision, the metrics and the verdict. The
block is replaced when it exists, so the tool can run after every parity run.
"""
from __future__ import annotations

import re
from pathlib import Path

from tools.parity import BLOCKED, FUNCTIONAL_VERIFIED, PUBLISHED_OUTPUT_PARITY, REFERENCE_PARITY
from tools.parity.cases import CASES
from tools.parity.records import ROOT, load_records

AUDIT = ROOT / "docs" / "MODEL_COMPATIBILITY_AUDIT.md"
BLOCK_START = "* Milestone 16 parity:"
RANK = {REFERENCE_PARITY: 0, PUBLISHED_OUTPUT_PARITY: 1, FUNCTIONAL_VERIFIED: 2, BLOCKED: 3}


def _fmt(x) -> str:
    if isinstance(x, str):
        return x
    if x is None:
        return "-"
    if isinstance(x, float):
        return "0" if x == 0 else f"{x:.3g}"
    return str(x)


def _case_line(rec: dict) -> str:
    results = rec.get("results") or []
    parts = []
    for r in results:
        m = r["metrics"]
        where = f" (channel {r['uvr6_channel']})" if r.get("uvr6_channel") is not None else ""
        parts.append(f"{r['reference_stem']} vs {r['uvr6_stem']}{where}: max abs {_fmt(m['max_abs'])}, mean {_fmt(m['mean_abs'])}, "
                     f"SNR {_fmt(m['snr_db'])} dB, {m['ref_samples']} / {m['out_samples']} samples"
                     + (", identical" if m.get("identical") else "") + (", pass" if r["pass"] else ", FAIL"))
    ref = rec["reference"]
    source = f"{ref.get('kind')} ({ref.get('repo')} at {ref.get('revision')})"
    extra = ""
    if ref.get("author_file"):
        extra = f", with the author's file {ref['author_file'].rsplit('/', 1)[-1]} ({ref.get('author_repo')} at {ref.get('author_revision')})"
    overrides = []
    cfg = rec.get("config") or {}
    if cfg.get("override"):
        overrides.append(f"forced {cfg['override']}")
    if cfg.get("patch"):
        overrides.append(f"added {cfg['patch']}")
    if cfg.get("cuda_override"):
        overrides.append(f"CUDA reference {cfg['cuda_override']}")
    if cfg.get("uvr6_file"):
        overrides.append(f"UVR6 ran its bundled {cfg['uvr6_file'].rsplit('/', 1)[-1]}")
    settings = "; ".join(overrides)
    text = (f"{rec['device'].upper()}: **{rec['status']}**, {rec['verdict']}. Reference {source}{extra}. "
            f"Fixture {rec['fixture']['file']} ({rec['fixture']['sha256'][:12]}), model SHA-256 {rec['model']['sha256'][:12]}"
            + (f", config SHA-256 {cfg['sha256'][:12]}" if cfg.get("sha256") else "") + "."
            + (f" Settings: {settings}." if settings else "")
            + (" " + " ".join(parts) + "." if parts else ""))
    if rec.get("notes"):
        text += " Notes: " + " ".join(n for n in rec["notes"] if n) + "."
    return text


def build_blocks() -> dict:
    """{row: (status, [lines])}: the best CPU status per row and one line per record."""
    records = load_records()
    by_key = {c.key: c for c in CASES}
    rows: dict = {}
    for rec in sorted(records, key=lambda r: (r["case"], r["device"])):
        case = by_key.get(rec["case"])
        if case is None:
            continue
        status, lines = rows.get(case.row, (None, []))
        if rec["device"] == "cpu":
            if status is None or RANK[rec["status"]] > RANK[status]:
                status = rec["status"]
        lines.append(f"  `{rec['case']}`: " + _case_line(rec))
        rows[case.row] = (status, lines)
    return rows


def update(text: str, rows: dict) -> str:
    # the summary table: the status cell of each covered row
    def fix_row(m):
        row = int(m.group(1))
        if row not in rows or rows[row][0] is None:
            return m.group(0)
        cells = m.group(0).rstrip("\n").split("|")
        cells[-2] = f" **{rows[row][0]}** (Milestone 16, see entry) "
        return "|".join(cells) + "\n"
    text = re.sub(r"^\| (\d+) \| .*\|\n", fix_row, text, flags=re.M)
    # the entries: a block after "Verification status" (or at the entry's end), replaced when present
    for row, (status, lines) in rows.items():
        heading = re.search(rf"^### Rows? {row}\b.*$|^### Rows? \d+ and {row}\b.*$|^### Rows? {row} and \d+\b.*$", text, flags=re.M)
        if heading is None:
            continue
        start = heading.end()
        nxt = re.search(r"^### |^## ", text[start:], flags=re.M)
        end = start + (nxt.start() if nxt else len(text[start:]))
        entry = text[start:end]
        entry = re.sub(rf"\n\* Milestone 16 parity:.*?(?=\n\* |\n\n|\Z)", "", entry, flags=re.S)
        block = f"\n{BLOCK_START} **{status or 'no CPU record'}**.\n" + "\n".join(lines) + "\n"
        entry = entry.rstrip("\n") + "\n" + block + "\n"
        text = text[:start] + entry + text[end:]
    return text


def main() -> int:
    rows = build_blocks()
    text = AUDIT.read_text(encoding="utf-8")
    new = update(text, rows)
    AUDIT.write_text(new, encoding="utf-8")
    print(f"updated {len(rows)} rows in {AUDIT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
