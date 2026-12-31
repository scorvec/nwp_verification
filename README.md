# mverify

Verify weather model output against quality-controlled observations. Point it at forecast files (GRIB, netCDF
or Zarr): it recognises the variables, units, times, grid and ensemble members, interpolates each field to the
stations that observed at its valid time, and scores it.

**Version 0.1.0.dev0**, a prototype: commands and columns may still change. Architecture and plan: [DESIGN.md](DESIGN.md).

## Install

```bash
pip install "mverify[all] @ git+https://github.com/scorvec/nwp_verification"
```

Python 3.11 or later. mverify is not on PyPI; to stay on one version, add `@` and a commit to the address.

## Use

```bash
# 1. Get observations once (into $MVERIFY_DB, else ~/.cache/mverify/obs.duckdb): the lite database
mverify db pull --since 2026-12-01

#    and add more if you wish
mverify db ghcnh --year 2026 --bbox conus      # surface stations (GHCNh)
mverify db soundings                           # recent radiosondes
mverify db precip --start 2026-10-01           # Stage IV and GPCP analyses (GPCP needs EARTHDATA_USERNAME/PASSWORD)

# 2. Check what was recognised in the files, then score
mverify inspect "gfs/*.grib2"
mverify score GFS="gfs/*.grib2" AIFS=aifs.zarr --region conus --out scores.json
```

`web/scorecard.html` draws a `scores.json` placed next to it. From Python:

```python
from mverify.verify import verify

result = verify({"GFS": ["gfs/*.grib2"]}, regions=["conus"])
result.table          # one row per model x network x variable x region x lead
result.scorecard()    # the JSON that --out writes
```

## The lite database

`mverify db pull` downloads the best observed places of the world: 934 surface stations and 433 radiosonde sites,
chosen from about 9,600 and 780. Each surface station gave clean temperature, dew point and wind at 90 % of the hours in at
least nine of eleven sample periods of a year, has no gross error, and is the best of its 2 degree box, so the
crowded networks of Europe and North America do not swamp the rest. Only values that passed every check are in it,
less single values far from the reports on both sides of them and station pressures too noisy to use.
How they were chosen, and the list: [lite.py](src/mverify/lite.py), [lite_stations.csv](src/mverify/db/lite_stations.csv).

Whatever you add with the commands below stays yours: pulling again renews the lite rows and never replaces an
observation you ingested yourself. `mverify db lite --since DATE` builds the same database from NOAA's archives.

### Query it with SQL

The database is one [DuckDB](https://duckdb.org) file, `~/.cache/mverify/obs.duckdb` unless `$MVERIFY_DB` says otherwise. For
SQL alone you need neither mverify nor the command above: download
[lite.duckdb](https://github.com/scorvec/nwp_verification/releases/download/lite/lite.duckdb), the last two months, and open
it with `duckdb lite.duckdb`, or from Python, R or any other language DuckDB has a client for.

| Table | One row per | Columns |
|---|---|---|
| `obs` | station, hour (UTC) and variable | `station_id`, `valid_time`, `variable`, `value`, `qc` (0 = passed every check), `lat` and `lon` of a drifting balloon, `source` |
| `stations` | station | `station_id`, `network` (`GHCNH` surface, `RAOB` radiosonde), `name`, `lat`, `lon`, `elev_m`, `wmo_id`, `icao`, `country` |
| `variables` | variable | `name` (`t2m`, `msl`, `z500` ...), `label`, `unit`, `lo` and `hi` limits |
| `qc_flags` | quality check | `bit`, `name`, `description` |

```sql
-- the coldest stations of December
SELECT s.name, s.country, min(o.value) AS lowest
FROM obs o JOIN stations s USING (station_id)
WHERE o.variable = 't2m' AND o.qc = 0 AND o.valid_time >= '2026-12-01'
GROUP BY ALL ORDER BY lowest LIMIT 10;

-- an airport hour by hour, one column a variable
PIVOT (SELECT valid_time, variable, value FROM obs JOIN stations USING (station_id)
       WHERE icao = 'KMIA' AND variable IN ('t2m', 'td2m', 'ws10') AND qc = 0)
ON variable USING first(value) ORDER BY valid_time;

-- the temperature profile over a radiosonde site
SELECT v.level_hpa, o.value, v.unit
FROM obs o JOIN variables v ON v.name = o.variable
WHERE o.station_id = 'RAOB:72451' AND o.valid_time = '2026-12-15 00:00' AND o.variable LIKE 't%' AND v.kind = 'upper'
ORDER BY v.level_hpa DESC;

-- nothing downloaded: DuckDB reads what it needs of a month from the web
SELECT station_id, max(value) FROM 'https://github.com/scorvec/nwp_verification/releases/download/lite/obs-2026-12.parquet'
WHERE variable = 'ws10' GROUP BY ALL ORDER BY 2 DESC LIMIT 10;
```

### Credit

The observations are NOAA's: cite GHCNh (NCEI, Global Historical Climatology Network hourly) and IGRA2
([doi:10.7289/V5X63K0Q](https://doi.org/10.7289/V5X63K0Q)).

## What it scores

| Truth | Variables | Scores |
|---|---|---|
| Surface stations (GHCNh) | 2 m temperature and dew point, station and sea-level pressure, 10 m wind, 24 h gauge precipitation | bias, MAE, RMSE, error SD, correlation; wind-speed distribution |
| Radiosondes | height, temperature and wind at 1000–100 hPa, specific humidity at 1000–300 hPa; 70–10 hPa on request (`mandatory_levels(levels=...)`) | the same, plus vector wind RMSE |
| Ensembles | any of the above | fair CRPS, ensemble-mean RMSE, spread, spread/skill, paired tests between ensembles |
| Precipitation analyses (Stage IV, GPCP) | 24 h precipitation | ETS, frequency bias, POD, FAR, FSS at 50–400 km, bias and RMSE maps |

Models named together are compared on the observations they all have, and the scorecard marks which
differences are significant. `--grid DEG` first averages every model onto one regular grid. Each score also has
a version that allows for observation error (`rmse_oc`, `crps_oe`, `ssr_oe`). How stations and model grid points
are made comparable: [DESIGN.md](DESIGN.md#making-observations-and-the-model-comparable).

## Building blocks

```python
from mverify import present_weather as pw
from mverify.area import area_mean

# Balloons and stations crowd a few countries: let each 10 degree cell weigh its area, shared among what is in it
bias = area_mean(forecast - observed, lat, lon)
rmse = area_mean((forecast - observed) ** 2, lat, lon) ** 0.5

# What was falling at the hour, from the METAR and SPECI reports around it and their remarks
reports = [pw.read(time, weather, raw, kelvin) for time, weather, raw, kelvin in station]
kind, kelvin, told_by = pw.falling(reports, hour)  # pw.SNOW, 271.2, "remarks"
```

## Commands

```
mverify inspect FILES...                 variables, inits, leads, grid and members recognised
mverify score [NAME=]FILES... [options]  verify; --out scorecard JSON, --pairs matched pairs (Parquet),
                                         --snapshot DIR_OR_URL to read a published snapshot instead of --db
mverify db init | status                 create or upgrade a database; rows, stations, time span, QC rates
mverify db pull [--since D] [--bbox B]   download the lite database, or the new months of it
mverify db lite --since DATE             build the lite database from NOAA's archives
mverify db release DIR                   write a database as the monthly files that pull reads
mverify db ghcnh --year Y [--bbox B]     surface observations (--since/--until limit the window)
mverify db soundings                     recent radiosonde levels from the scorvec.com mirror
mverify db igra --since DATE             radiosondes from IGRA2 (--archive por for the whole record)
mverify db precip --start DATE           precipitation analyses
mverify db sensors FILE.csv              thermometer and anemometer heights
mverify db export DIR                    write the Parquet snapshot
```

`mverify <command> --help` lists every option.

## Develop

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
```
