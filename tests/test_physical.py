import pytest

from chokepoints import physical

pytest.importorskip("searoute")


def test_asia_europe_goes_through_the_red_sea_and_around_africa_when_it_closes():
    before = physical.route("China", "North Europe", ())
    assert {"Suez Canal", "Bab el-Mandeb Strait", "Malacca Strait"} <= set(before["chokepoints"])
    after = physical.route("China", "North Europe", ("babalmandab", "panama"))
    assert "Cape of Good Hope" in after["chokepoints"]
    assert "Suez Canal" not in after["chokepoints"]
    assert after["nm"] > before["nm"] * 1.2


def test_closing_hormuz_strands_the_gulf():
    assert not physical.route("Persian Gulf", "China", ("ormuz",))["reachable"]


def test_distance_to_route():
    line = [(0.0, 0.0), (10.0, 0.0)]
    assert physical._distance_to_route_km((5.0, 1.0), line) == pytest.approx(110.6, rel=0.01)
