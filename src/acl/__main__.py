"""Command line: ``python -m acl run CONFIG`` and ``python -m acl report RUN_DIR``."""

from __future__ import annotations

import argparse
import sys

import yaml

from .experiment import report, run_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="acl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run every (teacher, seed) in a YAML config")
    r.add_argument("config")
    r.add_argument("--out", default="results")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    p = sub.add_parser("report", help="re-summarise a finished run directory")
    p.add_argument("run_dir")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        with open(args.config) as fh:
            cfg = yaml.safe_load(fh)
        if args.seeds:
            cfg["seeds"] = args.seeds
        out = run_config(cfg, args.out, args.workers)
        print(f"wrote {out / 'report.md'}")
    else:
        print(f"wrote {report(args.run_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
