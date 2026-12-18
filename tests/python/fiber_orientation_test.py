from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest

from utils import load_operator_class, load_operator_module

from tomviz_pipeline.dataset import LegacyDataset as Dataset


@pytest.fixture(scope='module')
def fo() -> ModuleType:
    return load_operator_module('FiberOrientation')


def fibers(direction: tuple[float, float, float], size: int = 48,
           noise: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Parallel fibers of radius 2.5 along direction, 8 voxels apart, and
    the unit direction."""
    d = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    u = np.cross(d, [1, 0, 0] if abs(d[0]) < 0.9 else [0, 1, 0])
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    grid = np.indices((size,) * 3).astype(float)
    a = (np.tensordot(u, grid, 1) + 4) % 8 - 4
    b = (np.tensordot(w, grid, 1) + 4) % 8 - 4
    volume = (np.hypot(a, b) < 2.5).astype(np.float32)
    volume += np.random.default_rng(0).normal(
        0, noise, volume.shape).astype(np.float32)
    return np.asfortranarray(volume), d


def test_smallest_eigenvector(fo: ModuleType) -> None:
    g = np.random.default_rng(1).standard_normal((1000, 3, 3))
    m = g @ g.transpose(0, 2, 1)
    m[0] = np.diag([0.0, 2.0, 2.0])  # a fiber along x
    m[1] = np.diag([1.0, 1.0, 1.0])  # no direction
    m[2] = 0
    parts = [m[:, i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1),
                                     (0, 2), (1, 2))]
    vector, *found = fo.smallest_eigenvector(parts)
    values, vectors = np.linalg.eigh(m)
    np.testing.assert_allclose(np.array(found).T, values, atol=1e-9)
    cosine = np.abs((vector.T * vectors[:, :, 0]).sum(axis=1))
    np.testing.assert_allclose(cosine[3:], 1, atol=1e-9)
    np.testing.assert_allclose(np.abs(vector[:, 0]), [1, 0, 0])
    assert not vector[:, 1:3].any()


def test_directions_of_fibers(fo: ModuleType) -> None:
    for direction in ((0, 0, 1), (1, 1, 0.2), (1, -0.5, 0.7)):
        volume, d = fibers(direction, noise=0.5)
        vector, anisotropy = fo.orientation(volume, 1.0, 4.0, threads=4)
        inner = (slice(8, -8),) * 3
        cosine = np.abs(np.tensordot(d, vector[(slice(None), *inner)], 1))
        error = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
        assert np.median(error) < 1.5 and np.percentile(error, 95) < 3
        assert np.median(anisotropy[inner]) > 0.6
    # No direction in noise alone
    _, anisotropy = fo.orientation(np.random.default_rng(2).random(
        (32, 32, 32), dtype=np.float32), 1.0, 4.0)
    assert np.median(anisotropy) < 0.3


def test_tiles_give_the_whole_result(fo: ModuleType) -> None:
    volume, _ = fibers((1, -0.5, 0.7), size=40, noise=0.5)
    volume = np.asfortranarray(volume[:, :37, :33])
    whole = fo.orientation(volume, 0.5, 1.0)
    done = []
    # Tiles 28 voxels wide, 4 times the overlap of these scales
    with patch.object(fo, 'MIN_TILE', 1), patch.object(fo, 'EIGEN_CHUNK',
                                                       1000):
        tiled = fo.orientation(volume, 0.5, 1.0, threads=3,
                               progress=done.append)
    assert len(done) == 8 and done[-1] == 1
    np.testing.assert_array_equal(tiled[0], whole[0])
    np.testing.assert_array_equal(tiled[1], whole[1])


def test_problem_volumes(fo: ModuleType) -> None:
    # Flat layers have no direction in their plane
    layers = np.zeros((24, 24, 24), dtype=np.float32, order='F')
    layers[:, :, 12:] = 1
    vector, anisotropy = fo.orientation(layers, 1.0, 2.0)
    assert anisotropy.max() < 0.01
    # NaN spreads, but only as far as the Gaussians reach
    volume, _ = fibers((0, 0, 1), size=32)
    volume[0, 0, 0] = np.nan
    vector, anisotropy = fo.orientation(volume, 1.0, 2.0)
    assert np.isfinite(vector).all() and np.isfinite(anisotropy).all()
    assert not vector[:, :3, :3, :3].any() and vector[:, 20, 20, 20].any()
    with pytest.raises(ValueError, match='noise'):
        fo.orientation(volume, 0.2, 2.0)
    with pytest.raises(ValueError, match='positive'):
        fo.orientation(volume, 1.0, 0.0)
    # A stop is noticed inside a tile, even with a single tile
    asked = []

    def stop() -> bool:
        asked.append(1)
        return len(asked) > 1
    assert fo.orientation(volume, 1.0, 2.0, should_stop=stop) is None
    assert len(asked) == 2
    # Tiles shrink until every thread has one
    done = []
    fo.orientation(volume, 1.0, 2.0, threads=4, progress=done.append)
    assert len(done) >= 4
    # An error leaves the tiles not yet started alone
    started = []

    def broken(*args: object) -> None:
        started.append(1)
        raise MemoryError
    with patch.object(fo, '_tile', broken), patch.object(fo, 'MIN_TILE', 1):
        with pytest.raises(MemoryError):
            fo.orientation(np.zeros((64, 64, 64), np.float32), 1.0, 1.0)
    assert len(started) == 1


def test_summary(fo: ModuleType) -> None:
    # Along z everywhere but in the measured slab x = 0, along -x
    direction = np.moveaxis(np.zeros((4, 5, 6, 3), dtype=np.float32,
                                     order='F'), 3, 0)
    direction[2] = 1
    direction[:, 0] = [[[-1]], [[0]], [[0]]]
    anisotropy = np.asfortranarray(np.full((4, 5, 6), 0.5, np.float32))
    anisotropy[0] = 0.9
    measured = np.zeros((4, 5, 6), dtype=bool, order='F')
    measured[0] = True
    with patch.object(fo, 'EIGEN_CHUNK', 7):
        row = dict(zip(fo.COLUMNS, fo.summary(direction, anisotropy,
                                              measured, 0)[0]))
    assert row['a_xx'] == pytest.approx(1) and row['a_zz'] == 0
    assert row['Principal X'] == pytest.approx(1)
    assert row['Mean Angle to Axis'] == pytest.approx(0)
    assert row['Mean Anisotropy'] == pytest.approx(0.9)
    assert row['Voxels Measured'] == 30


def test_operator(fo: ModuleType) -> None:
    # Fibers 30 degrees from z and 120 from x, in the x-z plane
    volume, d = fibers((-np.sin(np.pi / 6), 0, np.cos(np.pi / 6)), size=40)
    ds = Dataset({'scalars': volume})
    ds.spacing = [2.0, 2.0, 2.0]
    op = load_operator_class(fo)
    with patch('tomviz.utils.make_spreadsheet',
               side_effect=lambda columns, data: (columns, data)):
        result = op.transform(ds, phase='above')
        columns, table = result['orientation_tensor']
        assert columns == fo.COLUMNS
        row = dict(zip(columns, table[0]))
        assert row['Mean Angle to Axis'] == pytest.approx(30, abs=1.5)
        assert row['a_zz'] == pytest.approx(0.75, abs=0.03)
        assert row['a_xz'] == pytest.approx(-np.sqrt(3) / 4, abs=0.03)
        assert row['a_xx'] + row['a_yy'] + row['a_zz'] == pytest.approx(1)
        assert abs(row['a_xy']) < 0.01 and abs(row['a_yz']) < 0.01
        principal = [row[f'Principal {a}'] for a in 'XYZ']
        np.testing.assert_allclose(principal, d, atol=0.03)
        assert row['Voxels Measured'] == (volume >= 0.5).sum()
        child = result['orientation']
        assert child.active_name == 'Angle to Z (degrees)'
        angle = child.active_scalars
        assert np.median(angle[volume > 0.5]) == pytest.approx(30, abs=1)
        assert (child.scalars('Direction Z') >= 0).all()
        fiber = volume >= 0.5
        assert row['Mean Anisotropy'] == pytest.approx(
            child.scalars('Anisotropy')[fiber].mean(), rel=1e-5)
        # A direction has no sign: against x the angle is 60 degrees
        result = op.transform(ds, axis='x')
        child = result['orientation']
        _, table = result['orientation_tensor']
        np.testing.assert_allclose(table[0, 6:9], -d, atol=0.03)
        assert np.median(child.active_scalars[fiber]) == pytest.approx(
            60, abs=1)
        assert (child.scalars('Direction X') >= 0).all()

        _, table = op.transform(ds, min_anisotropy=0.5)[
            'orientation_tensor']
        assert 0.8 * volume.size < table[0, -1] < 0.99 * volume.size
        assert table[0, -2] > 0.8
        columns, table = op.transform(ds, axis='x', phase='below',
                                      threshold=-1)['orientation_tensor']
        assert table[0, -1] == 0 and np.isnan(table[0, 0])

        # No gradient, no direction and no angle
        flat = Dataset({'scalars': np.ones((20, 20, 20), dtype=np.float32)})
        result = op.transform(flat)
        assert result['orientation_tensor'][1][0, -1] == 0
        assert np.isnan(result['orientation'].active_scalars).all()

        op._operator_wrapper._canceled = True
        assert op.transform(ds) is None
        op._operator_wrapper._canceled = False
    ds.spacing = [1.0, 1.0, 2.0]
    with pytest.raises(RuntimeError, match='cubic'):
        op.transform(ds)
    ds.spacing = [1.0, 1.0, 1.0]
    with pytest.raises(RuntimeError, match='axis'):
        op.transform(ds, axis='w')
    with pytest.raises(RuntimeError, match='phase'):
        op.transform(ds, phase='some')
