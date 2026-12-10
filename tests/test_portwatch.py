import json
import re

import pandas as pd
import pytest

from chokepoints import portwatch as pw


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeService:
    """Mimics the ArcGIS table: metadata, count, paginated query."""

    def __init__(self, n_records=2_350, max_records=10_000, date_type="esriFieldTypeDateOnly", errors=(),
                 ports=("chokepoint1",), fail_distinct=False):
        self.fields = [
            {"name": "ObjectId", "type": "esriFieldTypeOID"},
            {"name": "date", "type": date_type},
            {"name": "portid", "type": "esriFieldTypeString"},
            {"name": "portname", "type": "esriFieldTypeString"},
            {"name": "n_total", "type": "esriFieldTypeInteger"},
            {"name": "capacity", "type": "esriFieldTypeInteger"},
        ]
        day = pd.Timestamp("2024-01-01")
        self.records = [
            {
                "ObjectId": i + 1,
                "date": (day + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
                if date_type == "esriFieldTypeDateOnly"
                else int((day + pd.Timedelta(days=i)).timestamp() * 1000),
                "portid": ports[i % len(ports)],
                "portname": "Suez Canal",
                "n_total": i % 50,
                "capacity": 1000 * (i % 50),
            }
            for i in range(n_records)
        ]
        self.max_records = max_records
        self.errors = list(errors)  # error payloads returned before the real answers
        self.fail_distinct = fail_distinct
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, dict(params)))
        if self.errors:
            return FakeResponse({"error": self.errors.pop(0)})
        if not url.endswith("/query"):
            return FakeResponse({"type": "Table", "objectIdField": "ObjectId",
                                 "maxRecordCount": self.max_records, "fields": self.fields})
        if params.get("returnCountOnly") == "true":
            return FakeResponse({"count": len(self.records)})
        if params.get("returnDistinctValues") == "true":
            if self.fail_distinct:
                return FakeResponse({"error": {"code": 400, "message": "not supported"}})
            ports = sorted({r["portid"] for r in self.records})
            return FakeResponse({"features": [{"attributes": {"portid": p}} for p in ports]})
        match = re.search(r"portid = '([^']+)'", params["where"])
        records = [r for r in self.records if not match or r["portid"] == match.group(1)]
        start, size = params["resultOffset"], min(params["resultRecordCount"], self.max_records)
        page = records[start: start + size]
        return FakeResponse({"features": [{"attributes": r} for r in page],
                             "exceededTransferLimit": start + size < len(records)})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(pw.time, "sleep", lambda s: None)


def test_pages_through_the_whole_table_in_a_stable_order():
    service = FakeService(n_records=2_350)
    df = pw.fetch_table(session=service, page_size=1_000, partition_by=None)

    assert len(df) == 2_350 and df["ObjectId"].is_unique
    pages = [p for _, p in service.calls if "resultOffset" in p]
    assert [p["resultOffset"] for p in pages] == [0, 1_000, 2_000]
    assert all(p["orderByFields"] == "ObjectId ASC" for p in pages)


def test_downloads_one_chokepoint_at_a_time():
    service = FakeService(n_records=3_000, ports=("cp1", "cp2", "cp3"))
    df = pw.fetch_table(session=service, page_size=600)
    assert len(df) == 3_000 and df["ObjectId"].is_monotonic_increasing
    pages = [p for _, p in service.calls if "resultOffset" in p]
    for port in ("cp1", "cp2", "cp3"):
        offsets = [p["resultOffset"] for p in pages if f"portid = '{port}'" in p["where"]]
        assert offsets == [0, 600]  # 1000 rows each: no deep offsets


def test_falls_back_to_one_pagination_if_values_cannot_be_listed():
    service = FakeService(n_records=1_200, ports=("cp1", "cp2"), fail_distinct=True)
    df = pw.fetch_table(session=service, page_size=500)
    assert len(df) == 1_200
    assert all("portid =" not in p["where"] for _, p in service.calls if "resultOffset" in p)


def test_date_only_strings_are_parsed_as_dates():
    df = pw.fetch_table(session=FakeService(n_records=3))
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df["date"].iloc[0] == pd.Timestamp("2024-01-01")


def test_epoch_millisecond_dates_still_work():
    df = pw.fetch_table(session=FakeService(n_records=3, date_type="esriFieldTypeDate"))
    assert df["date"].iloc[2] == pd.Timestamp("2024-01-03")


def test_page_size_never_exceeds_the_service_limit():
    service = FakeService(n_records=10, max_records=4)
    pw.fetch_table(session=service, page_size=2_000)
    assert {p["resultRecordCount"] for _, p in service.calls if "resultRecordCount" in p} == {4}


def test_token_required_is_retried():
    service = FakeService(n_records=5, errors=[{"code": 499, "message": "Token Required"}])
    assert len(pw.fetch_table(session=service)) == 5


def test_non_retryable_error_fails_at_once():
    service = FakeService(errors=[{"code": 400, "message": "Invalid query"}] * 10)
    with pytest.raises(pw.PortWatchError, match="400"):
        pw.fetch_table(session=service)
    assert len(service.calls) == 1


def test_persistent_transient_error_gives_up_after_retries():
    service = FakeService(errors=[{"code": 503, "message": "busy"}] * 10)
    with pytest.raises(pw.PortWatchError, match="Failed after 3 attempts"):
        pw.get_json("https://example.invalid", {}, session=service, retries=2)


def test_validation_reports_every_problem_without_raising():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
        "portid": ["cp1", "cp1"], "portname": ["A", "A"],
        "n_total": [3, -1], "capacity": [10, 20],
    })
    problems = pw.validate(df)
    assert any("duplicated" in p for p in problems) and any("negative" in p for p in problems)
    pw.require_usable(df)  # still worth keeping


def test_unusable_tables_are_refused():
    with pytest.raises(pw.PortWatchError, match="empty"):
        pw.require_usable(pd.DataFrame())
    with pytest.raises(pw.PortWatchError, match="capacity"):
        pw.require_usable(pd.DataFrame({"date": [1], "portid": ["a"], "portname": ["A"], "n_total": [1]}))


def test_snapshot_is_dated_and_documented(tmp_path):
    df = pd.DataFrame({
        "date": pd.to_datetime(["2026-11-20", "2026-11-22"]),
        "portid": ["cp1", "cp1"], "portname": ["A", "A"], "n_total": [3, 4], "capacity": [10, 20],
    })
    path = pw.save_snapshot(df, tmp_path, pd.Timestamp("2026-11-30").date(), problems=["x"])

    assert path.name == "daily_chokepoints_data_2026-11-30.parquet"
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["rows"] == 2 and meta["snapshot_date"] == "2026-11-30"
    assert meta["last_date"] == "2026-11-22" and meta["publication_lag_days"] == 8
    assert meta["validation_problems"] == ["x"]
    pd.testing.assert_frame_equal(pd.read_parquet(path), df, check_dtype=False)
