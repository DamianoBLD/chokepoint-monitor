"""The snapshot store, queried in place with DuckDB.

Bronze is the folder of dated snapshots: one full copy of the table per day, so after a year it
holds tens of millions of rows. Vintage selection and revision statistics run as SQL over the
parquet files instead of loading every snapshot into pandas; everything downstream works on
one vintage (~70k rows). Semantics match `prep.py`, and tests check that the two agree.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import duckdb
import pandas as pd

from .portwatch import DATASET
from .prep import AGE_BUCKETS, AGE_LABELS

Day = str | dt.date | pd.Timestamp


class SnapshotStore:
    def __init__(self, raw_dir: str | Path, dataset: str = DATASET):
        files = sorted(Path(raw_dir).glob(f"{dataset}_*.parquet"))
        if not files:
            raise FileNotFoundError(f"No {dataset}_*.parquet in {raw_dir}")
        self.con = duckdb.connect()
        pattern = (Path(raw_dir).resolve() / f"{dataset}_*.parquet").as_posix().replace("'", "''")
        self.con.execute(f"""
            CREATE VIEW bronze AS
            SELECT * EXCLUDE (filename, date),
                   CAST(date AS DATE) AS date,
                   CAST(regexp_extract(filename, '(\\d{{4}}-\\d{{2}}-\\d{{2}})', 1) AS DATE) AS snapshot_date
            FROM read_parquet('{pattern}', filename = true, union_by_name = true)
        """)
        self.columns = set(self.con.execute("DESCRIBE bronze").df()["column_name"])
        # within one snapshot, a duplicated (portid, date) keeps the last row the service returned
        self._tiebreak = ", ObjectId DESC" if "ObjectId" in self.columns else ""

    def _df(self, sql: str, params: list | None = None) -> pd.DataFrame:
        df = self.con.execute(sql, params or []).df()
        for col in ("date", "snapshot_date", "last_date"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        if "portid" in df.columns:
            df["portid"] = df["portid"].astype("string")
        return df

    def snapshots(self) -> list[pd.Timestamp]:
        return list(self._df("SELECT DISTINCT snapshot_date FROM bronze ORDER BY 1")["snapshot_date"])

    def _vintage(self, where: str = "TRUE", params: list | None = None) -> pd.DataFrame:
        return self._df(f"""
            SELECT * EXCLUDE (rn) FROM (
                SELECT *, row_number() OVER (
                    PARTITION BY portid, date ORDER BY snapshot_date DESC{self._tiebreak}) AS rn
                FROM bronze WHERE {where})
            WHERE rn = 1 ORDER BY portid, date
        """, params)

    def latest(self) -> pd.DataFrame:
        """For each (portid, date), the value in the most recent snapshot."""
        return self._vintage()

    def as_of(self, day: Day) -> pd.DataFrame:
        """The data exactly as known on `day`: only snapshots published up to then."""
        out = self._vintage("snapshot_date <= CAST(? AS DATE)", [str(pd.Timestamp(day).date())])
        if out.empty:
            raise ValueError(f"No snapshot on or before {day}")
        return out

    def truncate_at(self, day: Day) -> pd.DataFrame:
        """The latest vintage cut at `day`: optimistic, later revisions are already in."""
        out = self.latest()
        out = out[out["date"] <= pd.Timestamp(day)].reset_index(drop=True)
        if out.empty:
            raise ValueError(f"No data on or before {day}")
        return out

    def publication_lag(self) -> pd.DataFrame:
        return self._df("""
            SELECT snapshot_date, max(date) AS last_date, count(*) AS rows,
                   date_diff('day', max(date), snapshot_date) AS publication_lag_days
            FROM bronze GROUP BY snapshot_date ORDER BY snapshot_date
        """)

    def revision_profile(self, metric: str = "capacity") -> pd.DataFrame:
        """Relative revision still to come, by the age of a day when it was published."""
        cases = " ".join(
            f"WHEN age_days >= {lo} AND age_days < {hi} THEN '{label}'"
            for lo, hi, label in zip(AGE_BUCKETS[:-1], AGE_BUCKETS[1:], AGE_LABELS, strict=True)
        )
        order = " ".join(f"WHEN '{label}' THEN {i}" for i, label in enumerate(AGE_LABELS))
        return self._df(f"""
            WITH one AS (
                SELECT portid, date, snapshot_date, {metric} AS v FROM (
                    SELECT *, row_number() OVER (
                        PARTITION BY portid, date, snapshot_date ORDER BY snapshot_date{self._tiebreak}) AS rn
                    FROM bronze) WHERE rn = 1),
            final AS (
                SELECT portid, date, v AS final, snapshot_date AS final_snapshot FROM (
                    SELECT *, row_number() OVER (PARTITION BY portid, date ORDER BY snapshot_date DESC) AS rn
                    FROM one) WHERE rn = 1),
            obs AS (
                SELECT date_diff('day', o.date, o.snapshot_date) AS age_days,
                       CASE WHEN f.final > 0 THEN abs(o.v - f.final) / f.final END AS abs_rev
                FROM one o JOIN final f USING (portid, date)
                WHERE o.snapshot_date < f.final_snapshot),
            bucketed AS (SELECT CASE {cases} END AS age_bucket, abs_rev FROM obs)
            SELECT age_bucket, count(abs_rev) AS n,
                   median(abs_rev) AS median_abs_rev,
                   quantile_cont(abs_rev, 0.9) AS p90_abs_rev,
                   avg(CASE WHEN abs_rev <= 0.01 THEN 1.0 ELSE 0.0 END) FILTER (WHERE abs_rev IS NOT NULL)
                       AS share_within_1pct
            FROM bucketed GROUP BY age_bucket ORDER BY CASE age_bucket {order} END
        """)
