import numpy as np
import pytest

from mverify.area import area_mean, cells, weights


def test_a_cell_shares_its_area_among_its_observations():
    lat, lon = np.array([51.0, 52, 53, 5]), np.array([1.0, 2, 3, 181])
    w = weights(lat, lon)
    a, b = np.cos(np.deg2rad(55)), np.cos(np.deg2rad(5))
    assert w == pytest.approx(np.array([a / 3, a / 3, a / 3, b]) / (a + b))
    assert area_mean(np.array([3.0, 3, 3, 0]), lat, lon) == pytest.approx(3 * a / (a + b))


def test_a_dense_network_does_not_pull_the_mean():
    """Observations of a smooth field on every cell, a hundred extra in one: the mean is the sphere's."""
    la, lo = (g.ravel() for g in np.meshgrid(np.arange(-85, 90, 10.0), np.arange(5, 360, 10.0), indexing="ij"))
    extra = np.random.default_rng(1).uniform(0, 10, (2, 100))
    lat, lon = np.append(la, 60 + extra[0]), np.append(lo, extra[1])
    field = np.sin(np.deg2rad(lat)) ** 2  # its mean over the sphere is 1/3
    assert field.mean() > 0.5
    assert area_mean(field, lat, lon) == pytest.approx(1 / 3, abs=0.01)


def test_missing_values_drop_out_before_a_cell_is_shared():
    x = np.array([[1.0, np.nan, 5], [1, 3, np.nan], [np.nan] * 3])
    lat, lon = np.array([1.0, 2, -1]), np.array([359.0, -1, 0.5])
    assert area_mean(x, lat, lon) == pytest.approx([3, 2, np.nan], nan_ok=True)
    assert np.isnan(area_mean(x, lat, lon, min_obs=3)).all()
    drift = np.stack([lat, lat, lat]), np.stack([lon, lon, [np.nan] * 3])
    assert area_mean(x, *drift)[:2] == pytest.approx([3, 2])


def test_cells_at_the_edges_of_the_map():
    assert list(cells([-90, 90, 0, np.nan], [0, -0.0001, 360, 5], 10)) == [0, 647, 324, -1]
    with pytest.raises(ValueError, match="divide"):
        cells([0], [0], 7)
