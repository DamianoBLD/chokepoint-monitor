"""Client for the IMF PortWatch daily chokepoint table (ArcGIS REST service).

Facts about the service that the code relies on (checked December 2026):
- the data is a *table* (id 0), not a feature layer: the service lists no layers;
- `date` is `esriFieldTypeDateOnly` and arrives as a "YYYY-MM-DD" string, not epoch ms;
- `maxRecordCount` is 10000 and pagination with resultOffset is supported;
- queries occasionally fail with error 499 "Token Required": treated as transient.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

SERVICE_URL = (
    "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/"
    "Daily_Chokepoints_Data/FeatureServer"
)
TABLE_ID = 0
DATASET = "daily_chokepoints_data"
REQUIRED_COLUMNS = ("date", "portid", "portname", "n_total", "capacity")
RETRYABLE_ERROR_CODES = {429, 498, 499, 500, 502, 503, 504}
DEFAULT_PAGE_SIZE = 5000  # below maxRecordCount (10000): one page holds a chokepoint's whole history
TIMEOUT = (15, 120)  # seconds to connect, seconds between bytes
DATE_FIELD_TYPES = {"esriFieldTypeDate", "esriFieldTypeDateOnly"}


log = logging.getLogger("chokepoints")


class PortWatchError(RuntimeError):
    """The service answered, but not with usable data."""


def table_url(service_url: str = SERVICE_URL, table_id: int = TABLE_ID) -> str:
    return f"{service_url}/{table_id}"


def get_json(
    url: str,
    params: dict[str, Any],
    *,
    session: Any = None,
    retries: int = 4,
    backoff: float = 2.0,
    timeout: float | tuple[float, float] = TIMEOUT,
) -> dict:
    """GET a JSON payload; retry network errors and transient ArcGIS errors."""
    http = session or requests
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = http.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
        else:
            error = payload.get("error")
            if not error:
                return payload
            last_error = PortWatchError(f"ArcGIS error {error.get('code')}: {error.get('message')}")
            if error.get("code") not in RETRYABLE_ERROR_CODES:
                raise last_error
        if attempt < retries:
            time.sleep(backoff * 2**attempt)
    raise PortWatchError(f"Failed after {retries + 1} attempts: {url} {params}") from last_error


def _to_datetime(values: pd.Series) -> pd.Series:
    """DateOnly fields come as strings, Date fields as epoch ms: accept both."""
    if pd.api.types.is_datetime64_any_dtype(values):
        out = values
    elif pd.api.types.is_numeric_dtype(values):
        out = pd.to_datetime(values, unit="ms", utc=True).dt.tz_localize(None)
    else:
        out = pd.to_datetime(values.str.slice(0, 10), format="%Y-%m-%d")
    return out.dt.normalize()


def parse_fields(df: pd.DataFrame, field_types: dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    for name, ftype in field_types.items():
        if name in out.columns and ftype in DATE_FIELD_TYPES:
            out[name] = _to_datetime(out[name])
    if "portid" in out.columns:
        out["portid"] = out["portid"].astype("string")
    return out


def _partitions(query_url: str, field: str, where: str, session, **kw) -> list | None:
    """Distinct values of `field`, or None if the service will not list them."""
    try:
        payload = get_json(query_url, {"where": where, "outFields": field, "returnDistinctValues": "true",
                                       "returnGeometry": "false", "f": "json"}, session=session, **kw)
    except PortWatchError as exc:
        log.warning("cannot list %s values (%s): falling back to one long pagination", field, exc)
        return None
    values = sorted({f["attributes"][field] for f in payload.get("features", []) if f["attributes"].get(field)})
    return values or None


def fetch_table(
    url: str | None = None,
    *,
    where: str = "1=1",
    page_size: int = DEFAULT_PAGE_SIZE,
    session: Any = None,
    partition_by: str | None = "portid",
    **request_kwargs: Any,
) -> pd.DataFrame:
    """Download the whole table in a stable order, one chokepoint at a time.

    Deep `resultOffset` pages are slow on ArcGIS, so the table is split by `partition_by`
    (each chokepoint's history fits in one or two pages) and progress is logged as it goes.
    """
    url = url or table_url()
    http = session or requests.Session()
    clock = time.perf_counter()
    meta = get_json(url, {"f": "json"}, session=http, **request_kwargs)
    oid = meta.get("objectIdField") or "ObjectId"
    size = min(page_size, int(meta.get("maxRecordCount") or page_size))
    field_types = {f["name"]: f["type"] for f in meta.get("fields", [])}

    query_url = f"{url}/query"
    total = get_json(query_url, {"where": where, "returnCountOnly": "true", "f": "json"},
                     session=http, **request_kwargs)["count"]
    log.info("PortWatch table: %d rows to download", total)
    parts = _partitions(query_url, partition_by, where, http, **request_kwargs) if partition_by in field_types else None
    clauses = [where] if parts is None else [f"({where}) AND {partition_by} = '{p}'" for p in parts]

    frames, done = [], 0
    for i, clause in enumerate(clauses, 1):
        offset = 0
        while True:
            page = get_json(query_url, {"where": clause, "outFields": "*", "orderByFields": f"{oid} ASC",
                                        "resultOffset": offset, "resultRecordCount": size, "f": "json"},
                            session=http, **request_kwargs)
            rows = [feature["attributes"] for feature in page.get("features", [])]
            if rows:
                frames.append(pd.DataFrame.from_records(rows))
                offset += len(rows)
                done += len(rows)
            if not rows or (len(rows) < size and not page.get("exceededTransferLimit")):
                break
        log.info("%d/%d %s: %d/%d rows (%.0fs)", i, len(clauses), clause.split("=")[-1].strip(" '") if parts else "",
                 done, total, time.perf_counter() - clock)

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(df) != total:
        raise PortWatchError(f"Expected {total} rows, got {len(df)} (table updated mid-download?)")
    if total and not df[oid].is_unique:
        raise PortWatchError(f"Duplicated {oid}: pagination is not stable")
    return parse_fields(df.sort_values(oid, kind="stable").reset_index(drop=True), field_types)


def require_usable(df: pd.DataFrame) -> None:
    """The minimum to keep a snapshot at all: rows, and the columns everything else needs."""
    if df.empty:
        raise PortWatchError("The service returned an empty table")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise PortWatchError(f"Missing columns {missing}; got {list(df.columns)}")


def validate(df: pd.DataFrame) -> list[str]:
    """Data contract. Returns every problem found; an empty list means clean.

    A snapshot with problems is still saved (bronze keeps what was published, warts
    included) and its problems go in the sidecar; silver deals with them.
    """
    problems = []
    if df[["portid", "date"]].isna().any().any():
        problems.append("null keys")
    dupes = int(df.duplicated(["portid", "date"]).sum())
    if dupes:
        problems.append(f"{dupes} duplicated (portid, date)")
    numeric = [c for c in df.columns if c.startswith(("n_", "capacity"))]
    negatives = int((df[numeric] < 0).any(axis=1).sum())
    if negatives:
        problems.append(f"{negatives} rows with negative values")
    return problems


def content_hash(df: pd.DataFrame) -> str:
    ordered = df.sort_values(["portid", "date"]).reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(ordered, index=False).values.tobytes()).hexdigest()


def snapshot_path(out_dir: str | Path, snapshot_date: dt.date, dataset: str = DATASET) -> Path:
    return Path(out_dir) / f"{dataset}_{snapshot_date.isoformat()}.parquet"


def save_snapshot(
    df: pd.DataFrame,
    out_dir: str | Path,
    snapshot_date: dt.date,
    dataset: str = DATASET,
    source_url: str | None = None,
    problems: list[str] | None = None,
) -> Path:
    """Write `<dataset>_<YYYY-MM-DD>.parquet` plus a JSON sidecar describing it.

    The date in the file name is the vintage: what PortWatch published on that day.
    """
    path = snapshot_path(out_dir, snapshot_date, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)

    meta: dict[str, Any] = {
        "dataset": dataset,
        "snapshot_date": snapshot_date.isoformat(),
        "retrieved_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "rows": int(len(df)),
        "source_url": source_url or table_url(),
        "validation_problems": problems or [],
    }
    if {"portid", "date"} <= set(df.columns) and len(df):
        last_day = pd.Timestamp(df["date"].max()).date()
        meta |= {
            "chokepoints": int(df["portid"].nunique()),
            "first_date": pd.Timestamp(df["date"].min()).date().isoformat(),
            "last_date": last_day.isoformat(),
            "publication_lag_days": (snapshot_date - last_day).days,
            "sha256": content_hash(df),
        }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path
