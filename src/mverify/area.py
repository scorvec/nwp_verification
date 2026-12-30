"""Area means of scattered observations.

Observing networks are dense over a few countries and absent over most oceans, so a plain mean over
stations is a mean over Europe and the United States. Here each cell of a regular latitude-longitude
mesh carries its own area, shared among the observations inside it: a lone island sounding stands for
its whole cell, one of thirty over Germany for a thirtieth of it. Empty cells do not count, so the mean is
over the area observed, not the whole region.
"""

from __future__ import annotations

import numpy as np

CELL = 10.0  # degrees


def cells(lat: np.ndarray, lon: np.ndarray, size: float = CELL) -> np.ndarray:
    """The mesh cell of each place, counted eastward then northward from 90S 0E; -1 where a coordinate is missing.

    ``size`` divides 180. Either longitude convention.
    """
    rows = round(180 / size)
    if abs(rows * size - 180) > 1e-6:
        raise ValueError("the cell size must divide 180 degrees")
    lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
    ok = np.isfinite(lat) & np.isfinite(lon)
    row = np.clip((np.where(ok, lat, 0) + 90) // size, 0, rows - 1).astype(int)
    col = (np.where(ok, lon, 0) % 360 // size).astype(int) % (2 * rows)
    return np.where(ok, row * 2 * rows + col, -1)


def weights(lat: np.ndarray, lon: np.ndarray, size: float = CELL) -> np.ndarray:
    """Each observation's share of its cell's area; they add up to 1. Zero where a coordinate is missing."""
    at = cells(lat, lon, size)
    ok = at >= 0
    w = np.zeros(at.shape)
    row = at[ok] // (2 * round(180 / size))
    w[ok] = np.cos(np.deg2rad((row + 0.5) * size - 90)) / np.bincount(at[ok])[at[ok]]
    total = w.sum()
    return w / total if total > 0 else w


def area_mean(x: np.ndarray, lat: np.ndarray, lon: np.ndarray, size: float = CELL, min_obs: int = 1) -> np.ndarray:
    """The area mean of x (..., observation); lat and lon are its places, one set or one per value (balloons drift).

    Missing values drop out before a cell is shared. NaN with fewer than ``min_obs`` observations. For a
    root-mean-square error take the area mean of the squared errors, then the root.
    """
    x = np.asarray(x, float)
    lat, lon = (np.broadcast_to(np.asarray(c, float), x.shape) for c in (lat, lon))
    out = np.full(x.shape[:-1], np.nan)
    for i in np.ndindex(out.shape):
        ok = np.isfinite(x[i]) & np.isfinite(lat[i]) & np.isfinite(lon[i])
        if ok.sum() >= max(min_obs, 1):
            out[i] = x[i][ok] @ weights(lat[i][ok], lon[i][ok], size)
    return out[()]
