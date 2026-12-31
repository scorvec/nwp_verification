import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from mverify import lite
from mverify.cli import main
from mverify.db.store import ObsStore, ValidationError


def obs(ids=("GHCNH:A", "GHCNH:B"), times=("2026-10-31 23:00", "2026-11-01 00:00"), value=10.0, source="ghcnh:FM15", **kw):
    index = pd.MultiIndex.from_product([ids, times], names=["station_id", "valid_time"])
    return index.to_frame(index=False).assign(variable="t2m", value=value, source=source, **kw)


@pytest.fixture
def released(store, stations, tmp_path):
    store.upsert_stations(stations)
    store.upsert_obs(obs())
    store.upsert_obs(obs(ids=("GHCNH:C",), value=40.0, qc=4))
    return tmp_path / "out", lite.release(store, tmp_path / "out")


def test_the_released_database_answers_sql_and_the_readmes_queries_run(released):
    out, _ = released
    with duckdb.connect(str(out / lite.DATABASE), read_only=True) as con:
        assert con.execute("SELECT count(*), max(qc) FROM obs JOIN stations USING (station_id)").fetchone() == (4, 0)
        readme = (Path(__file__).parents[1] / "README.md").read_text()
        queries = readme.split("```sql\n")[1].split("```")[0].split(";\n")
        assert len(queries) == 5
        for q in queries[:-1]:
            con.execute(q.replace(lite.ROOT, str(out)).replace("obs-2026-12", "obs-2026-11"))
    with ObsStore.open(out / lite.DATABASE, read_only=True) as s:
        assert len(s.fetch_obs(["t2m"], "2026-10-01", "2026-12-01")) == 4


def values(store):
    return {(r.station_id, str(r.valid_time)[5:13]): r.value for r in store.con.execute("SELECT * FROM obs").df().itertuples()}


def test_only_clean_observations_are_released_month_by_month(released):
    out, index = released
    assert {n: f["rows"] for n, f in index["files"].items()} == {"obs-2026-10.parquet": 2, "obs-2026-11.parquet": 2}
    with ObsStore.memory() as s:
        assert lite.pull(s, root=str(out), progress=lambda _: None) == 4
        assert lite.pull(s, root=str(out), progress=lambda _: None) == 0  # nothing new
        assert set(s.con.execute("SELECT DISTINCT source FROM obs").df()["source"]) == {"lite:ghcnh:FM15"}
        bad = s.check_integrity()
        assert not any(v for k, v in bad.items() if k != "stations_without_obs")
    with ObsStore.memory() as s:
        assert lite.pull(s, since="2026-11-15", root=str(out), progress=lambda _: None) == 2


def test_a_renewed_month_replaces_its_rows_and_never_the_users(store, stations, released):
    out, index = released
    with ObsStore.memory() as mine:
        mine.upsert_stations(stations.assign(t_height_m=1.5))
        mine.upsert_obs(obs(ids=("GHCNH:A",), times=("2026-11-01 00:00",), value=11.0))
        pull = partial(lite.pull, mine, root=str(out), progress=lambda _: None)
        assert pull() == 3
        assert values(mine)["GHCNH:A", "11-01 00"] == 11.0
        # the publisher withdraws one report and corrects another; October is no longer in its database
        store.con.execute("DELETE FROM obs WHERE station_id = 'GHCNH:B' OR valid_time < '2026-11-01'")
        store.upsert_obs(obs(ids=("GHCNH:C",), times=("2026-11-01 00:00",), value=5.0))
        renewed = lite.release(store, out, earlier=index)
        assert renewed["files"]["obs-2026-10.parquet"] == index["files"]["obs-2026-10.parquet"]
        assert pull() == 1
        assert values(mine) == {("GHCNH:A", "10-31 23"): 10.0, ("GHCNH:B", "10-31 23"): 10.0,
                                ("GHCNH:A", "11-01 00"): 11.0, ("GHCNH:C", "11-01 00"): 5.0}
        assert mine.con.execute("SELECT min(t_height_m) FROM stations").fetchone()[0] == 1.5


def test_a_value_standing_alone_is_not_released(store, stations, tmp_path):
    store.upsert_stations(stations)
    hours = pd.date_range("2026-11-05", periods=6, freq="3h")
    for var, seen in {"msl": [1012, 883, 1013, 1012, 1012, 1013], "ws10": [3, 28, 2, 3, 3, 3], "u10": [0, 28, 0, 0, 0, 0], "v10": [3, 0, 2, 3, 3, 3],
                      "t2m": [10, 21, 10, 10, 10, 10], "td2m": [0, 20, 20, 20, 20, 20]}.items():
        store.upsert_obs(pd.DataFrame({"station_id": "GHCNH:A", "valid_time": hours, "variable": var,
                                       "value": np.array(seen, float), "source": "x"}))
    # the same jump with no report near it cannot be judged, and stays
    store.upsert_obs(pd.DataFrame({"station_id": "GHCNH:B", "valid_time": hours[0] + pd.to_timedelta([0, 6, 12, 18, 24], unit="h"),
                                   "variable": "msl", "value": [1012.0, 960, 1012, 1012, 1012], "source": "x"}))
    store.upsert_obs(obs(ids=("GHCNH:C",), value=883.1, source="x").assign(variable="msl"))  # nothing to judge it by
    lite.release(store, tmp_path)
    with ObsStore.memory() as s:
        lite.pull(s, root=str(tmp_path), progress=lambda _: None)
        kept = s.con.execute("SELECT variable, count(*) FROM obs WHERE station_id = 'GHCNH:A' GROUP BY 1").fetchall()
        assert dict(kept) == {"msl": 5, "ws10": 5, "u10": 5, "v10": 5, "t2m": 6, "td2m": 6}
        assert s.con.execute("SELECT count(*) FROM obs WHERE station_id = 'GHCNH:B'").fetchone()[0] == 5
        assert "GHCNH:C" not in {k[0] for k in values(s)}


def test_erratic_pressure_goes_by_the_month_and_far_ones_singly(store, stations, tmp_path):
    store.upsert_stations(stations)
    hours = pd.date_range("2026-11-01", periods=300, freq="3h")
    steady = 1010 + 8 * np.sin(np.arange(300) / 10)
    noisy = np.where((np.arange(300) % 30 < 2) & (hours.month == 11), steady - 40, steady)
    far = pd.DataFrame({"station_id": "GHCNH:C", "valid_time": hours[::4], "variable": "msl", "value": steady[::4]})
    far.loc[5, "value"] = 883.0
    store.upsert_obs(pd.concat([far, *(pd.DataFrame({"station_id": s, "valid_time": hours, "variable": "sp", "value": v})
                                       for s, v in (("GHCNH:A", steady), ("GHCNH:B", noisy)))]).assign(source="x"))
    lite.release(store, tmp_path)
    with ObsStore.memory() as s:
        lite.pull(s, root=str(tmp_path), progress=lambda _: None)
        kept = dict(s.con.execute("SELECT station_id, count(*) FROM obs GROUP BY 1").fetchall())
    assert kept == {"GHCNH:A": 300, "GHCNH:B": (hours.month == 12).sum(), "GHCNH:C": 74}


@pytest.mark.parametrize("wind, stays", [(35.0, True), (5.0, False)])
def test_the_eye_of_a_storm_stays_where_the_wind_vouches_for_it(store, stations, tmp_path, wind, stays):
    store.upsert_stations(stations)
    hours = pd.date_range("2026-11-05", periods=9, freq="3h")
    eye = np.array([1008, 1003, 990, 960, 902, 962, 991, 1004, 1009.0])
    for var, seen in {"msl": eye, "sp": eye - 2, "ws10": np.where(np.isin(np.arange(9), range(1, 8)), wind, 4.0)}.items():
        store.upsert_obs(pd.DataFrame({"station_id": "GHCNH:A", "valid_time": hours, "variable": var, "value": seen, "source": "x"}))
    high = pd.DataFrame({"station_id": "GHCNH:B", "valid_time": hours, "variable": "msl", "value": 1079.5, "source": "x"})
    store.upsert_obs(high)
    lite.release(store, tmp_path)
    with ObsStore.memory() as s:
        lite.pull(s, root=str(tmp_path), progress=lambda _: None)
        kept = s.con.execute("SELECT station_id, variable, min(value) FROM obs WHERE variable <> 'ws10' GROUP BY 1, 2").fetchall()
    lowest = {(a, b): v for a, b, v in kept}
    assert (lowest.get(("GHCNH:A", "msl")), lowest.get(("GHCNH:A", "sp"))) == ((902.0, 900.0) if stays else (None, None))
    assert lowest["GHCNH:B", "msl"] == 1079.5


@pytest.mark.parametrize("wind, stays", [(35.0, True), (1.0, False), (None, True)])
def test_a_far_low_pressure_goes_only_where_the_wind_is_calm(store, stations, tmp_path, wind, stays):
    store.upsert_stations(stations)
    hours = pd.date_range("2026-11-05", periods=8, freq="6h")  # too far apart to judge by the reports either side
    seen = [1010.0, 1011, 1009, 910, 1010, 1011, 1012, 1010]
    if wind is not None:
        near = hours[3] + pd.to_timedelta([-1, 0, 1], unit="h")
        store.upsert_obs(pd.DataFrame({"station_id": "GHCNH:A", "valid_time": near, "variable": "ws10", "value": wind, "source": "x"}))
    store.upsert_obs(pd.DataFrame({"station_id": "GHCNH:A", "valid_time": hours, "variable": "msl", "value": seen, "source": "x"}))
    lite.release(store, tmp_path)
    with ObsStore.memory() as s:
        lite.pull(s, root=str(tmp_path), progress=lambda _: None)
        assert s.con.execute("SELECT min(value) FROM obs WHERE variable = 'msl'").fetchone()[0] == (910 if stays else 1009)


def test_a_month_with_too_few_stations_is_not_released(store, stations, tmp_path):
    store.upsert_stations(stations)
    store.upsert_obs(obs())
    store.upsert_obs(obs(ids=("GHCNH:C",), times=("2026-11-02 00:00",)))
    assert list(lite.release(store, tmp_path, least=3)["files"]) == ["obs-2026-11.parquet"]
    with pytest.raises(ValidationError, match="no month"):
        lite.release(store, tmp_path, least=4)


def test_two_regions_live_side_by_side(released):
    out, _ = released
    with ObsStore.memory() as s:
        for box, n in (((-101, 39, -99, 41), 2), ((-97, 41, -94, 43), 2), ((170, 41, -94, 43), 2)):
            assert lite.pull(s, bbox=box, root=str(out), progress=lambda _: None) == n
        assert len(values(s)) == 4


def test_a_damaged_file_is_refused_and_leaves_the_database_alone(released):
    out, _ = released
    path = out / "obs-2026-11.parquet"
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    with ObsStore.memory() as s:
        with pytest.raises(ValidationError, match="not the file the index describes"):
            lite.pull(s, since="2026-11-01", root=str(out), progress=lambda _: None)
        assert values(s) == {}
    (out / "index.json").write_text(json.dumps({"format": 99}))
    with pytest.raises(ValidationError, match="upgrade mverify"):
        lite.index(str(out))


def test_pull_from_a_web_server_on_the_command_line(released, tmp_path, capsys):
    out, _ = released
    handler = partial(SimpleHTTPRequestHandler, directory=str(out))
    handler.log_message = lambda *a: None
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        root = f"http://127.0.0.1:{server.server_port}"
        assert main(["db", "--db", str(tmp_path / "o.duckdb"), "pull", "--root", root, "--since", "2026-11-01"]) == 0
        with pytest.raises(FileNotFoundError, match="no lite database"):
            lite.index(root + "/elsewhere")
        server.shutdown()
    assert "2 observations added" in capsys.readouterr().out


def _pairs(folder, periods=5):
    """Pairs files of two models at six surface stations and a radiosonde site, one fault each."""
    rng = np.random.default_rng(0)
    where = {"GHCNH:GOOD": (40.5, -100.5), "GHCNH:RIVAL": (40.6, -100.4), "GHCNH:GAPS": (50.0, 10.0),
             "GHCNH:HOT": (60.0, 20.0), "GHCNH:BARO": (-30.0, 20.0), "GHCNH:PLAIN": (-30.0, 140.0), "RAOB:1": (0, 0)}
    files = []
    for k in range(periods):
        times = pd.date_range(f"2026-{k + 1:02d}-01", periods=20, freq="12h")
        rows = []
        for sid, (lat, lon) in where.items():
            names = lite.UPPER if sid == "RAOB:1" else ("t2m", "td2m", "ws10", "msl")
            for v in names:
                if sid == "GHCNH:PLAIN" and v == "msl":
                    continue
                for i, t in enumerate(times):
                    if sid == "GHCNH:GAPS" and i % 4 == 0:
                        continue
                    truth = 10 + round(rng.normal(), 1 if sid != "GHCNH:RIVAL" else 0)
                    seen = truth + 9 * (sid == "GHCNH:HOT" and v == "t2m") + 4 * (sid == "GHCNH:BARO" and v == "msl")
                    rows += [(sid, sid.split(":")[0], v, t, 12.0 * i, lat, lon, truth + e, seen) for e in (-0.5, 0.5)]
        path = folder / f"p{k}.parquet"
        pd.DataFrame(rows, columns=["station_id", "network", "variable", "valid_time", "lead_h", "lat", "lon", "fcst",
                                    "obs"]).to_parquet(path)
        files.append(path)
    return files


def test_choosing_drops_gaps_and_broken_sensors_and_keeps_one_station_a_box(tmp_path):
    got = lite.choose(lite.grade(_pairs(tmp_path)))
    assert list(got["station_id"]) == ["GHCNH:GOOD", "GHCNH:PLAIN", "RAOB:1"]
    assert got.set_index("station_id")["complete"].eq(1).all()
    assert list(got["pressure"][:2]) == [True, False]


def test_a_missed_period_is_forgiven_twice(tmp_path):
    g = lite.grade(_pairs(tmp_path))
    late = g[~((g["station_id"] == "GHCNH:PLAIN") & g["period"].isin(["p0", "p1"]))]
    assert "GHCNH:PLAIN" in set(lite.choose(late)["station_id"])
    assert "GHCNH:PLAIN" not in set(lite.choose(late, misses=1)["station_id"])


def test_the_packaged_list():
    s = lite.stations()
    assert s["station_id"].is_unique
    assert s["network"].value_counts()["GHCNH"] > 500
    assert s["network"].value_counts()["RAOB"] > 250
    assert s["lat"].between(-90, 90).all()
    assert {"GHCNH:USW00012839", "RAOB:72451"} <= set(s["station_id"])  # the README's examples: KMIA, Dodge City
    assert (s.loc[s["network"] == "GHCNH", "complete"] > 0.75).all()
