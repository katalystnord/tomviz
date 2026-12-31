from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage

from utils import load_operator_class, load_operator_module

from tomviz_pipeline.dataset import LegacyDataset as Dataset


@pytest.fixture(scope='module')
def dvc() -> ModuleType:
    return load_operator_module('DigitalVolumeCorrelation')


def speckle(shape: tuple[int, int, int] = (48, 48, 48),
            seed: int = 0) -> np.ndarray:
    """A random texture with features a few voxels across."""
    noise = np.random.default_rng(seed).random(shape)
    return ndimage.gaussian_filter(noise, 1.5).astype(np.float32)


def deform(volume: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The volume deformed by the displacement field u (shape + (3,),
    voxels): what was at X is at X + u(X), for a u that changes slowly,
    so that u(x) stands in for u(X)."""
    x = np.indices(volume.shape).astype(np.float64)
    return ndimage.map_coordinates(volume, x - np.moveaxis(u, -1, 0),
                                   order=3, mode='nearest').astype(
                                       np.float32)


def test_translation(dvc: ModuleType) -> None:
    f = speckle()
    shift = np.array([2.3, -1.7, 0.6])
    # Brighter and with more contrast too
    g = 2 * ndimage.shift(f, shift, order=3, mode='nearest') + 5
    u, correlation, whole = dvc.correlate(f, g, 12, 8, 6, 0.9)
    assert np.abs(whole - shift).max() < 1
    # Inside, where the subsets' material stays in the volume
    inner = u[1:-1, 1:-1, 1:-1]
    np.testing.assert_allclose(inner, np.broadcast_to(shift, inner.shape),
                               atol=0.02)
    assert np.nanmin(correlation[1:-1, 1:-1, 1:-1]) > 0.99
    # A best match on the edge of the search range is left out: here 2
    # voxels from where the search starts, with a range of 2
    center = np.array([24, 24, 24])
    assert np.isnan(dvc.match(f, g, center, 8, 2, np.array([0, 0, 1]),
                              0)[1])
    assert np.isfinite(dvc.match(f, g, center, 8, 3, np.array([0, 0, 1]),
                                 0)[1])
    # A subset whose material leaves the volume is left out: at y = 0
    assert np.isnan(correlation[:, 0]).all()
    assert dvc.correlate(f, g, 12, 8, 6, 0.9, should_stop=lambda: True) \
        is None


def test_stretch_and_strain(dvc: ModuleType) -> None:
    # Stretched 1% along x around the middle
    f = speckle((64, 40, 40), seed=1)
    x = np.indices(f.shape)[0].astype(np.float64)
    u = np.zeros(f.shape + (3,))
    u[..., 0] = 0.01 * (x - 32)
    measured, _, _ = dvc.correlate(f, deform(f, u), 12, 8, 4, 0.9)
    expected = 0.01 * (np.arange(measured.shape[0]) * 8 - 32)
    inner = measured[1:-1, 1:-1, 1:-1, 0]
    np.testing.assert_allclose(inner, np.broadcast_to(
        expected[1:-1, None, None], inner.shape), atol=0.03)
    volumetric, equivalent = dvc.strains(measured * [2.0, 1, 1],
                                         np.array([16.0, 8, 8]))
    # Physical units: voxels 2 long along x, the strain the same
    assert np.nanmedian(volumetric) == pytest.approx(0.01, abs=0.001)
    # Uniaxial: the equivalent strain is 2/3 of it
    assert np.nanmedian(equivalent) == pytest.approx(0.02 / 3, abs=0.001)


def test_flat_subsets_are_left_out(dvc: ModuleType) -> None:
    f = speckle((48, 48, 48), seed=2)
    f[:, :, 24:] = 0.5  # no texture in half the volume
    u, correlation, _ = dvc.correlate(f, ndimage.shift(f, (1, 0, 0)), 12, 8,
                                      4, 0.9)
    assert np.isnan(correlation[:, :, 4:]).all()
    assert np.isfinite(correlation[1:-1, 1:-1, 1]).all()


def test_operator(dvc: ModuleType) -> None:
    f = speckle((40, 40, 40), seed=3)
    g = ndimage.shift(f, (1.5, 0, -1), order=3, mode='nearest')
    ds = Dataset({'scalars': np.asfortranarray(f)})
    ds.spacing = [2.0, 1.0, 1.0]
    deformed = Dataset({'scalars': np.asfortranarray(g)})
    op = load_operator_class(dvc)

    def table(columns: list[str], data: np.ndarray,
              **kw: object) -> tuple[list[str], np.ndarray]:
        return columns, data
    with patch('tomviz.utils.make_spreadsheet', side_effect=table):
        result = op.transform(ds, deformed_dataset=deformed,
                              subset_size=12, step=8, search_range=4)
        child = result['displacement']
        assert child.active_name == 'Displacement'
        np.testing.assert_allclose(child.spacing, [16, 8, 8])
        assert child.active_scalars.shape == (5, 5, 5)
        # In physical units: 1.5 voxels of 2 along x
        inner = (slice(1, -1),) * 3
        np.testing.assert_allclose(child.scalars('Displacement X')[inner], 3,
                                   atol=0.05)
        np.testing.assert_allclose(child.scalars('Displacement Z')[inner],
                                   -1, atol=0.05)
        columns, summary = result['correlation_summary']
        assert dict(zip(columns, summary[0]))['Points'] == 125
        with pytest.raises(RuntimeError, match='same shape'):
            op.transform(ds, deformed_dataset=Dataset(
                {'scalars': np.asfortranarray(f[:-1])}))
        op._operator_wrapper._canceled = True
        assert op.transform(ds, deformed_dataset=deformed) is None
        op._operator_wrapper._canceled = False
