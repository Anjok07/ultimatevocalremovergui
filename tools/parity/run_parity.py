"""Run the reference parity cases and write their records.

    python -m tools.parity.run_parity                      every case, on the CPU
    python -m tools.parity.run_parity --cases a,b --device cuda
    python -m tools.parity.run_parity --list
    python -m tools.parity.run_parity --summary            rebuild the summary document from the records

The cache and the reference interpreter come from UVR_PARITY_CACHE and UVR_PARITY_PYTHON or
--cache / --python. A failing case writes its record (status BLOCKED / UNVERIFIED) and the run
goes on; the exit code is the number of cases that did not pass.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from tools.parity import REFERENCE_PARITY, PUBLISHED_OUTPUT_PARITY
from tools.parity.cases import CASES, cases_for
from tools.parity.harness import Env, ParityError, run_case
from tools.parity.records import RECORDS_DIR, SUMMARY_DOC, load_records, save_record, write_summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="", help="comma separated case keys (default: all)")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "both"))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--python", default=None, help="the reference interpreter")
    ap.add_argument("--records", default=str(RECORDS_DIR))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true", help="only rebuild the summary document")
    ap.add_argument("--discard-work", action="store_true", help="delete the work folders after each case")
    args = ap.parse_args(argv)
    if args.list:
        for case in CASES:
            print(f"{case.key:36s} row {case.row:>2}  {case.kind:24s} {case.reference.kind:9s} {case.model_name}")
        return 0
    records_dir = Path(args.records)
    if args.summary:
        path = write_summary(load_records(records_dir), SUMMARY_DOC)
        print("wrote", path)
        return 0
    env = Env(cache=args.cache, python=args.python)
    if not env.available():
        print("parity cache unavailable:", env.why_unavailable())
        return 2
    keys = [k for k in args.cases.split(",") if k] if args.cases else None
    failures = 0
    for case in cases_for(keys):
        devices = ("cpu", "cuda") if args.device == "both" else (args.device,)
        for device in devices:
            if device not in case.devices and args.device != device:
                continue
            print(f"=== {case.key} [{device}] {case.model_name}", flush=True)
            try:
                record = run_case(case, env, device, keep_work=not args.discard_work)
            except ParityError as e:
                print("   blocked:", e)
                failures += 1
                continue
            except Exception:
                traceback.print_exc()
                failures += 1
                continue
            path = save_record(record, records_dir)
            ok = record["status"] in (REFERENCE_PARITY, PUBLISHED_OUTPUT_PARITY)
            failures += 0 if ok else 1
            print(f"   {record['status']}: {record['verdict']}  ({record['timings']})  -> {path.name}", flush=True)
            for r in record["results"]:
                m = r["metrics"]
                print(f"      {r['reference_stem']:>22s} vs {r['uvr6_stem']:<18s} max {m['max_abs']:.3g} mean {m['mean_abs']:.3g} "
                      f"SNR {m['snr_db']} dB samples {m['ref_samples']}/{m['out_samples']} {'PASS' if r['pass'] else 'FAIL'}")
    write_summary(load_records(records_dir), SUMMARY_DOC)
    return failures


if __name__ == "__main__":
    sys.exit(main())
