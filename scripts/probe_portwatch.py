"""Diagnose the PortWatch service: what it exposes and what a query returns.

    python scripts/probe_portwatch.py

Use it when the download fails: it prints service tables, field types, record limits and the
raw format of the latest rows, without saving anything.
"""
from __future__ import annotations

import json
import sys

import requests

from chokepoints.portwatch import SERVICE_URL, table_url


def show(label: str, url: str, params: dict) -> dict | None:
    r = requests.get(url, params=params, timeout=60)
    print(f"\n== {label}\nHTTP {r.status_code}  {r.url}")
    try:
        payload = r.json()
    except ValueError:
        print("Not JSON:", r.text[:300])
        return None
    if "error" in payload:
        print("ERROR:", payload["error"])
        return None
    return payload


def main() -> int:
    service = show("service", SERVICE_URL, {"f": "json"})
    if service:
        print("layers:", [(x.get("id"), x.get("name")) for x in service.get("layers", [])])
        print("tables:", [(x.get("id"), x.get("name")) for x in service.get("tables", [])])
    table = show("table 0", table_url(), {"f": "json"})
    if table:
        print("type:", table.get("type"), "| maxRecordCount:", table.get("maxRecordCount"),
              "| objectIdField:", table.get("objectIdField"))
        print("fields:", [(f["name"], f["type"]) for f in table.get("fields", [])])
    count = show("row count", f"{table_url()}/query", {"where": "1=1", "returnCountOnly": "true", "f": "json"})
    if count:
        print("rows:", count.get("count"))
    latest = show("latest rows", f"{table_url()}/query", {
        "where": "1=1", "outFields": "*", "orderByFields": "date DESC", "resultRecordCount": 3, "f": "json",
    })
    if latest:
        for feature in latest.get("features", []):
            print(json.dumps(feature["attributes"]))
    return 0 if (table and count and latest) else 1


if __name__ == "__main__":
    sys.exit(main())
