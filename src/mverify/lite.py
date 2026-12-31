"""The lite database: the best observed places of the world, ready to download, to which a user adds more.

**Which stations.** ``lite_stations.csv`` lists them; ``grade`` and ``choose`` made it from the matched pairs of
several models over eleven 10-day periods of a year. A surface station is in when

  * it gave clean 2 m temperature, dew point and wind at COMPLETE of the hours asked for in every period but
    at most MISSES,
  * it has no gross error: its departure from the median of the models at days 0-3, averaged over a period, stays
    within GROSS in the median period and WORST times that in the worst one,
  * it is the best of its CELL-degree box: with sea-level pressure before without, reporting tenths of a degree
    before whole degrees, then the most complete.

A radiosonde station is in when it reached 100 hPa with height, temperature and wind on ASCENTS of the days, under
the same rules for misses and gross errors; none is thinned out.

The models only throw out what is broken (a station 60 K off, a barometer reduced from the wrong height). They never
rank stations: choosing those a model agrees with would flatter every model scored on them.

**How it travels.** ``release`` writes one Parquet file a month, the stations and an index with each file's SHA-256;
``pull`` reads the index and adds the months asked for to a database. Only values that passed every check are in them,
less those that stand alone: further than LONE from both the report before and the one after, each within LONE_HOURS, on
the same side of them (a wrong digit, knots read as m/s). A real squall between two calm hours can go with them.
Pressure goes too outside MSL_RANGE at sea level, further than FAR from the station's median of the month (below it only
where the station's wind shows no storm), or with fewer than FEW reports in the month to judge by; and a station's
pressures of a month altogether where ERRATIC of the steps between reports, and JUMPS of them at least, exceed LONE: some stations' pressure is noise.
A fall of pressure is excused where two reports within LONE_HOURS give a gale (qc.GALE), so the eye of a storm stays.
Their ``source`` starts with ``lite:``, so a later version of a month replaces the earlier one, and an observation the
user ingested directly is never touched. ``build`` makes the same rows from NOAA's archives. The months written last are
also there as one DuckDB file, for use with SQL alone.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from urllib.error import HTTPError

import duckdb
import numpy as np
import pandas as pd

from mverify.db import qc
from mverify.db.store import OBS_COLUMNS, STATION_COLUMNS, ObsStore, ValidationError, _lit
from mverify.ingest import http

ROOT = "https://github.com/scorvec/nwp_verification/releases/download/lite"
FORMAT = 1
TAG = "lite:"
DATABASE = "lite.duckdb"
READABLE_FROM = "v1.0.0"  # the oldest DuckDB that opens the published file

CELL = 2.0  # degrees of latitude; boxes are as wide in km
COMPLETE, ASCENTS = 0.90, 0.80
MISSES = 2  # periods
SURFACE = ("t2m", "td2m", "ws10")
UPPER = tuple(f"{v}{p}" for v in "ztuv" for p in (850, 500, 250, 100))
GROSS = {"t2m": 4.0, "td2m": 5.0, "ws10": 4.0, "msl": 2.5, "z500": 20.0, "z100": 50.0, "t500": 1.5, "t100": 2.5}
WORST = 2.5
LONE = {"t2m": 12.0, "td2m": 15.0, "msl": 8.0, "sp": 8.0, "ws10": 15.0}
LONE_HOURS = 3
MSL_RANGE, FAR = (900.0, 1080.0), 90.0  # hPa
ERRATIC, JUMPS, FEW = 0.02, 5, 5
WIND = ("u10", "v10", "ws10")  # one report: they go together


# --------------------------------------------------------------------------- choosing the stations

def grade(pairs: Sequence[str | Path]) -> pd.DataFrame:
    """One row per station, variable and pairs file (``mverify score --pairs``; each file one period): the share of
    the hours and of the days it observed, and its mean departure from the models' median at days 0-3."""
    out = []
    with duckdb.connect() as con:
        for f in pairs:
            out.append(con.execute(f"""
                WITH o AS (SELECT station_id, network, variable, valid_time, any_value(obs) AS obs,
                                  any_value(lat) AS lat, any_value(lon) AS lon,
                                  median(fcst) FILTER (lead_h <= 72) AS model
                           FROM read_parquet({_lit(f)}) GROUP BY ALL),
                     n AS (SELECT network, count(DISTINCT valid_time) AS hours,
                                  count(DISTINCT valid_time::DATE) AS days FROM o GROUP BY network)
                SELECT station_id, network, variable, {_lit(Path(f).stem)} AS period, avg(lat) AS lat, avg(lon) AS lon,
                       count(*) / any_value(hours) AS hours, count(DISTINCT valid_time::DATE) / any_value(days) AS days,
                       avg(obs - model) AS departure,
                       avg((abs(obs - round(obs)) < 0.02)::INT) AS whole
                FROM o JOIN n USING (network) GROUP BY station_id, network, variable""").df())
    return pd.concat(out, ignore_index=True)


def _regular(g: pd.DataFrame, need: Sequence[str], share: str, least: float, misses: int) -> pd.Series:
    """Whether each station gave every variable of ``need`` at ``least`` of the times, in all periods but ``misses``."""
    periods = g["period"].nunique()
    got = g[g["variable"].isin(need) & (g[share] >= least)].groupby(["station_id", "period"])["variable"].nunique()
    good = (got == len(need)).groupby("station_id").sum()
    return good.reindex(g["station_id"].unique(), fill_value=0) >= max(periods - misses, 1)


def _gross(g: pd.DataFrame) -> pd.Index:
    """The stations with a gross error in any variable of GROSS."""
    g = g[g["variable"].isin(list(GROSS))]
    d = g["departure"].abs().groupby([g["station_id"], g["variable"]]).agg(["median", "max"]).reset_index()
    limit = d["variable"].map(GROSS)
    return pd.Index(d.loc[(d["median"] > limit) | (d["max"] > WORST * limit), "station_id"].unique())


def choose(g: pd.DataFrame, cell: float = CELL, misses: int = MISSES) -> pd.DataFrame:
    """The stations of the lite database from ``grade``'s rows: station_id, network, lat, lon, complete, pressure."""
    broken, out = _gross(g), []
    for network, need, share, least in (("GHCNH", SURFACE, "hours", COMPLETE), ("RAOB", UPPER, "days", ASCENTS)):
        n = g[g["network"] == network]
        if n.empty:
            continue
        s = n.groupby("station_id").agg(network=("network", "first"), lat=("lat", "median"), lon=("lon", "median"))
        s["complete"] = n[n["variable"].isin(need)].groupby("station_id")[share].mean()
        s = s[_regular(n, need, share, least, misses).reindex(s.index) & ~s.index.isin(broken)]
        if network == "GHCNH":
            s["pressure"] = _regular(n, ("msl",), share, least, misses).reindex(s.index)
            tenths = n[n["variable"] == "t2m"].groupby("station_id")["whole"].mean() < 0.9
            row = np.floor((s["lat"] + 90) / cell)
            around = np.maximum(1, np.round(360 / cell * np.cos(np.deg2rad((row + 0.5) * cell - 90))))
            s["_cell"] = row * 1e6 + np.floor(s["lon"] % 360 / 360 * around)
            s["_tenths"] = tenths.reindex(s.index)
            s = s.sort_index().sort_values(["pressure", "_tenths", "complete"], ascending=False, kind="stable")
            s = s.drop_duplicates("_cell").drop(columns=["_cell", "_tenths"])
        out.append(s)
    return pd.concat(out).sort_index().reset_index()


def stations() -> pd.DataFrame:
    """The stations of the lite database."""
    with resources.files("mverify.db").joinpath("lite_stations.csv").open() as f:
        return pd.read_csv(f)


# --------------------------------------------------------------------------- making it

def build(store: ObsStore, since, until=None, workers: int = 8, progress=print) -> int:
    """Ingest the lite stations' observations in [since, until] from NOAA's archives (GHCNh, IGRA2)."""
    from mverify.db.store import db_path
    from mverify.ingest import ghcnh, igra
    since = pd.Timestamp(since)
    now = pd.Timestamp.now("UTC").tz_localize(None)
    until = now if until is None else pd.Timestamp(until)
    ids = stations()["station_id"]
    surface = [s.removeprefix("GHCNH:") for s in ids if s.startswith("GHCNH:")]
    n = ghcnh.ingest(store, list(range(since.year, until.year + 1)), ids=surface, since=since, until=until,
                     workers=workers, progress=progress)
    listed = igra.station_list(db_path().parent / "cache")["id"]
    upper = [s for s in listed if igra.station_id(s) in set(ids)]
    # this year's files start in January; earlier ascents are in the whole record
    for archive in (("por",) if since.year < now.year else ()) + (("y2d",) if until.year >= now.year else ()):
        n += igra.ingest(store, since=since, until=until, archive=archive, stations=upper, workers=workers,
                         progress=progress)
    return n


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def release(store: ObsStore, out: str | Path, earlier: dict | None = None, least: int = 0) -> dict:
    """Write the database's clean observations as the files ``pull`` reads, one a month; returns the index.

    ``earlier`` is the index already published: its months that this database does not hold stay listed, so a
    database of the last weeks renews those months and leaves the rest as they are. A month with observations from
    fewer than ``least`` stations is not written: an archive that was down must not replace good files.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(bad := {k: v for k, v in store.check_integrity().items() if v and k != "stations_without_obs"}):
        raise ValidationError(f"the database fails its integrity audit: {bad}")
    _find_lone(store)
    months = [r[0] for r in store.con.execute(
        "SELECT strftime(valid_time, '%Y-%m') AS month FROM obs ANTI JOIN _lone USING (station_id, valid_time, variable) "
        "WHERE qc = 0 GROUP BY 1 "
        "HAVING count(DISTINCT station_id) >= ? ORDER BY 1", [least]).fetchall()]
    if not months:
        raise ValidationError(f"no month has clean observations from {least} stations")
    files = dict((earlier or {}).get("files", {}))
    for month in months:
        path = out / f"obs-{month}.parquet"
        # three decimals hold every value as reported, two a drifting balloon's place to 1 km
        rounded = {"value": 3, "lat": 2, "lon": 2}
        cols = ", ".join(f"round({c}, {rounded[c]}) AS {c}" if c in rounded else c for c in OBS_COLUMNS[:-1])
        store.con.execute(
            f"COPY (SELECT {cols}, CASE WHEN starts_with(source, {_lit(TAG)}) THEN source ELSE {_lit(TAG)} || source "
            f"END AS source FROM obs o ANTI JOIN _lone USING (station_id, valid_time, variable) "
            f"WHERE qc = 0 AND strftime(valid_time, '%Y-%m') = {_lit(month)} "
            f"ORDER BY variable, station_id, valid_time) TO {_lit(path)} (FORMAT parquet, COMPRESSION zstd)")
        rows, first, last = store.con.execute(
            f"SELECT count(*), min(valid_time), max(valid_time) FROM read_parquet({_lit(path)})").fetchone()
        files[path.name] = {"month": month, "rows": rows, "first": f"{first:%Y-%m-%dT%H}", "last": f"{last:%Y-%m-%dT%H}",
                            "bytes": path.stat().st_size, "sha256": _sha(path)}
    path = out / "stations.parquet"
    store.con.execute(f"COPY (SELECT {', '.join(STATION_COLUMNS)} FROM stations ORDER BY station_id) TO {_lit(path)} "
                      "(FORMAT parquet, COMPRESSION zstd)")
    index = {"format": FORMAT, "made": f"{pd.Timestamp.now('UTC'):%Y-%m-%dT%H:%MZ}",
             "stations": {"rows": store.con.execute("SELECT count(*) FROM stations").fetchone()[0],
                          "bytes": path.stat().st_size, "sha256": _sha(path)},
             "files": dict(sorted(files.items()))}
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    _database(out, months[0], months[-1])
    return index


def _find_lone(store: ObsStore) -> None:
    """The clean surface values the lite database leaves out (LONE, MSL_RANGE, FAR, ERRATIC), as the temporary table _lone."""
    limits = " ".join(f"WHEN {_lit(v)} THEN {x}" for v, x in LONE.items())
    near = f"INTERVAL {LONE_HOURS} HOUR"
    store.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _lone AS
        WITH n AS (SELECT station_id, valid_time, variable, value, CASE variable {limits} END AS most,
                          value - lag(value) OVER w AS before, value - lead(value) OVER w AS after,
                          valid_time - lag(valid_time) OVER w AS gap, lead(valid_time) OVER w - valid_time AS next_gap,
                          count(*) FILTER (variable = 'ws10') OVER around AS winds,
                          count(*) FILTER (variable = 'ws10' AND value >= {qc.GALE}) OVER around AS gales,
                          variable IN {qc.PRESSURE} AND gales >= 2 AS storm
                   FROM obs WHERE qc = 0 AND variable IN ({", ".join(map(_lit, LONE))})
                   WINDOW w AS (PARTITION BY station_id, variable ORDER BY valid_time),
                          around AS (PARTITION BY station_id ORDER BY valid_time
                                     RANGE BETWEEN {near} PRECEDING AND {near} FOLLOWING)),
             m AS (SELECT *, median(value) OVER month AS usual, count(*) OVER month AS reports,
                          avg((abs(before) > most AND NOT storm)::INT) FILTER (gap <= {near}) OVER month AS erratic,
                          count(*) FILTER (gap <= {near} AND abs(before) > most AND NOT storm) OVER month AS jumps
                   FROM n WINDOW month AS (PARTITION BY station_id, variable, date_trunc('month', valid_time))),
             bad AS (SELECT * FROM m WHERE (gap <= {near} AND next_gap <= {near} AND before * after > 0 AND NOT (storm AND before < 0)
                                            AND least(abs(before), abs(after)) > most)
                     OR (variable = 'msl' AND value NOT BETWEEN {MSL_RANGE[0]} AND {MSL_RANGE[1]})
                     OR (variable IN {qc.PRESSURE}
                         AND (value - usual > {FAR} OR (usual - value > {FAR} AND gales < least(2, winds))))
                     OR (variable IN {qc.PRESSURE} AND (reports < {FEW} OR (erratic >= {ERRATIC} AND jumps >= {JUMPS}))))
        SELECT station_id, valid_time, unnest(CASE WHEN variable = 'ws10' THEN {list(WIND)} ELSE [variable] END)
               AS variable FROM bad""")


def _database(out: Path, first: str, last: str) -> None:
    """The released months from ``first`` to ``last`` as one database, an mverify database like any other."""
    path = out / DATABASE
    path.unlink(missing_ok=True)
    duckdb.connect(str(path), config={"storage_compatibility_version": READABLE_FROM}).close()
    with ObsStore.open(path) as s:
        pull(s, since=first, until=last, root=str(out), progress=lambda _: None)
        s.con.execute("CHECKPOINT")


# --------------------------------------------------------------------------- fetching it

def _bytes(root: str, name: str) -> bytes:
    if "://" in root:
        return http.get(f"{root.rstrip('/')}/{name}")
    return (Path(root) / name).read_bytes()


def index(root: str = ROOT) -> dict:
    """The index of the published lite database."""
    try:
        got = json.loads(_bytes(root, "index.json"))
    except (HTTPError, FileNotFoundError) as e:
        raise FileNotFoundError(f"no lite database at {root}; `mverify db lite` builds one from NOAA's archives") from e
    if got.get("format") != FORMAT:
        raise ValidationError(f"the lite database at {root} has format {got.get('format')}, this mverify reads "
                              f"{FORMAT}; upgrade mverify")
    return got


def _checked(root: str, name: str, sha256: str, folder: Path) -> Path:
    body = _bytes(root, name)
    if hashlib.sha256(body).hexdigest() != sha256:
        raise ValidationError(f"{name} is not the file the index describes: the download was damaged, or the "
                              "database is being renewed; try again in a few minutes")
    path = folder / name
    path.write_bytes(body)
    return path


def pull(store: ObsStore, since=None, until=None, bbox=None, root: str = ROOT, progress=print) -> int:
    """Add the published months that touch [since, until] to the database; returns the rows added.

    A month already there in the same version is skipped. ``bbox`` (lon_min, lat_min, lon_max, lat_max) keeps the
    stations inside it. Observations ingested by other means stay as they are.
    """
    got = index(root)
    lo = "0000-00" if since is None else f"{pd.Timestamp(since):%Y-%m}"
    hi = "9999-99" if until is None else f"{pd.Timestamp(until):%Y-%m}"
    area = "" if bbox is None else "@" + ",".join(f"{x:g}" for x in bbox)
    todo = [(name, f) for name, f in got["files"].items() if lo <= f["month"] <= hi
            and store.ingested_version("lite", f["month"] + area) != f["sha256"]]
    progress(f"lite: {len(todo)} month(s) to fetch, {sum(f['bytes'] for _, f in todo) / 1e6:.0f} MB")
    total = 0
    if not todo:
        return total
    where = "true"
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        inside = f"lon BETWEEN {x0} AND {x1}" if x0 <= x1 else f"(lon >= {x0} OR lon <= {x1})"
        where = f"lat BETWEEN {y0} AND {y1} AND {inside}"
    cols, scols = ", ".join(OBS_COLUMNS), ", ".join(STATION_COLUMNS)
    with tempfile.TemporaryDirectory(prefix="mverify-lite-") as tmp:
        places = _lit(_checked(root, "stations.parquet", got["stations"]["sha256"], Path(tmp)))
        for name, f in todo:
            path = _checked(root, name, f["sha256"], Path(tmp))
            month = pd.Timestamp(f["month"] + "-01")
            span = [month.to_pydatetime(), (month + pd.offsets.MonthBegin()).to_pydatetime()]
            with store.transaction():
                store.con.execute("DELETE FROM obs WHERE valid_time >= ? AND valid_time < ? "
                                  f"AND starts_with(source, {_lit(TAG)}) "
                                  f"AND station_id IN (SELECT station_id FROM stations WHERE {where})", span)
                store.con.execute(f"INSERT INTO stations ({scols}) SELECT {scols} FROM read_parquet({places}) "
                                  f"WHERE {where} ON CONFLICT (station_id) DO NOTHING")
                n = store.con.execute(
                    f"INSERT INTO obs ({cols}) SELECT {cols} FROM read_parquet({_lit(path)}) b "
                    f"WHERE station_id IN (SELECT station_id FROM read_parquet({places}) WHERE {where}) "
                    "AND variable IN (SELECT name FROM variables) AND NOT EXISTS (SELECT 1 FROM obs o WHERE o.station_id = b.station_id "
                    "AND o.valid_time = b.valid_time AND o.variable = b.variable)").fetchone()[0]
                store.con.execute(
                    "INSERT INTO ingest_log (source, object_key, version, rows_in, rows_kept) "
                    "VALUES ('lite', ?, ?, ?, ?) ON CONFLICT (source, object_key) DO UPDATE SET "
                    "version = excluded.version, rows_in = excluded.rows_in, rows_kept = excluded.rows_kept, "
                    "ingested_at = now()", [f["month"] + area, f["sha256"], f["rows"], n])
            path.unlink()
            total += n
            progress(f"  {f['month']}: {n:,} observations, to {f['last']}Z")
    return total
