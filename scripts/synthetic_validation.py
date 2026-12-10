"""Validation on synthetic data with known truth: the README table, generated.

    python scripts/synthetic_validation.py

Runs the whole pipeline on `tests/synthetic.py` data, whose disruptions and rerouting shares
are set by construction, and writes the comparison between the `synthetic:start` and
`synthetic:end` markers of the README.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from chokepoints.evaluation import detection_summary  # noqa: E402
from chokepoints.pipeline import run  # noqa: E402
from chokepoints.portwatch import save_snapshot  # noqa: E402
from synthetic import make_latest, make_snapshots, truth  # noqa: E402

START, END = "<!-- synthetic:start -->", "<!-- synthetic:end -->"


def pct(x) -> str:
    return "–" if pd.isna(x) else f"{100 * x:.0f}%"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", default="README.md", type=Path)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw"
        for snap in make_snapshots(make_latest(), ["2026-11-23", "2026-11-30", "2026-12-07"]):
            save_snapshot(snap.drop(columns="snapshot_date"), raw, snap["snapshot_date"].iloc[0].date())
        t = run(raw, Path(tmp) / "gold", detection=True)
    truth_ = truth()
    d = t["monitor_daily"]
    last = d[(d["metric"] == "capacity") & (d["date"] == d["date"].max())].set_index("portname")
    c = t["corridor_balance"]
    c = c[c["date"] == c["date"].max()].set_index("metric")
    sp = t["spells"]
    found = sp[(sp["trigger"] == "detected") & (sp["portname"] == truth_["undeclared"][0])]
    others = sp[(sp["trigger"] == "detected") & (sp["portname"] != truth_["undeclared"][0])]
    offset = (found["start_date"].iloc[0] - pd.Timestamp(truth_["undeclared"][1])).days if len(found) else None
    bt = t["backtest_metrics"]
    cov = bt[(bt["metric"] == "capacity") & (bt["bucket"] == 0)]["coverage_95"].median()
    det = detection_summary(t["detection_trials"]).set_index("drop")
    net = t["network_response"]
    red = net[net["event"] == "red_sea"].set_index("portname")

    rows = [
        ("Hormuz, volume vs. normal", pct(truth_["hormuz_ratio"]),
         f"{pct(last.loc['Strait of Hormuz', 'ratio_7d'])} ({last.loc['Strait of Hormuz', 'status']})"),
        ("Bab el-Mandeb, volume vs. normal", pct(truth_["bab_ratio"]),
         f"{pct(last.loc['Bab el-Mandeb Strait', 'ratio_7d'])} ({last.loc['Bab el-Mandeb Strait', 'status']})"),
        ("Red Sea rerouted share, all cargo", pct(truth_["share_all"]),
         f"{pct(c.loc['capacity', 'rerouted_share'])} (90% interval {pct(c.loc['capacity', 'share_p05'])}"
         f" to {pct(c.loc['capacity', 'share_p95'])})"),
        ("… same, without the growth index", pct(truth_["share_all"]),
         pct(c.loc["capacity", "rerouted_share_unadjusted"])),
        ("… containers / tankers", f"{pct(truth_['share_container'])} / {pct(truth_['share_tanker'])}",
         f"{pct(c.loc['capacity_container', 'rerouted_share'])} / {pct(c.loc['capacity_tanker', 'rerouted_share'])}"),
        ("Growth index (2% a year since Nov 2023)", f"{truth_['growth_index']:.3f}",
         f"{c.loc['capacity', 'growth_index']:.3f}"),
        ("Undeclared 40% drop (Malacca, May 2022)", "found",
         "found, start " + (f"{offset:+d} days" if offset is not None else "–") if len(found) else "missed"),
        ("Other alerts outside known episodes", "0", str(len(others))),
        ("Network edge Red Sea → Cape of Good Hope", "substitute", red.loc["Cape of Good Hope", "edge"]),
        ("Network edge Red Sea → Malacca (no effect built in)", "none", red.loc["Malacca Strait", "edge"]),
        ("95% band coverage, 7–13 days ahead", "95%", pct(cov)),
        ("Detection of a 25% / 50% drop", "–",
         f"{pct(det.loc[0.25, 'detection_rate'])} / {pct(det.loc[0.5, 'detection_rate'])}, median "
         f"{det.loc[0.25, 'median_delay_days']:.0f} / {det.loc[0.5, 'median_delay_days']:.0f} days"),
    ]
    table = "\n".join(["| Check | Truth | Estimate |", "|---|---|---|",
                       *[f"| {a} | {b} | {e} |" for a, b, e in rows]])
    body = args.readme.read_text()
    head, rest = body.split(START, 1)
    _, tail = rest.split(END, 1)
    args.readme.write_text(f"{head}{START}\n{table}\n{END}{tail}")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
