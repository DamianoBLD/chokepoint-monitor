"""Download today's snapshot of the PortWatch daily chokepoint table.

    python scripts/download_portwatch.py --out-dir data/raw

Writes data/raw/daily_chokepoints_data_<YYYY-MM-DD>.parquet and a JSON sidecar. Run it every
day (the `snapshot` workflow does): PortWatch revises recent days, and the only way to know
what was published on a given day is to have saved it that day.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys

from chokepoints.portwatch import PortWatchError, fetch_table, require_usable, save_snapshot, validate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="data/raw")
    parser.add_argument("--snapshot-date", help="YYYY-MM-DD; default: today in UTC")
    parser.add_argument("--attempts", type=int, default=2, help="full re-downloads if the table changes mid-way")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    snapshot_date = (
        dt.date.fromisoformat(args.snapshot_date)
        if args.snapshot_date
        else dt.datetime.now(dt.UTC).date()
    )
    for attempt in range(1, args.attempts + 1):
        try:
            df = fetch_table()
            require_usable(df)
            break
        except PortWatchError as exc:
            print(f"attempt {attempt}: {exc}", file=sys.stderr)
            if attempt == args.attempts:
                return 1

    problems = validate(df)
    path = save_snapshot(df, args.out_dir, snapshot_date, problems=problems)
    for problem in problems:
        print(f"warning: {problem} (snapshot kept; see the .json sidecar)", file=sys.stderr)
    meta = json.loads(path.with_suffix(".json").read_text())
    print(
        f"{path}: {meta['rows']} rows, {meta['chokepoints']} chokepoints, "
        f"{meta['first_date']} to {meta['last_date']}, publication lag {meta['publication_lag_days']} days"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
