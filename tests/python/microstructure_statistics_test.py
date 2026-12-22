from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest

from utils import load_operator_class, load_operator_module

from tomviz_pipeline.dataset import LegacyDataset as Dataset


@pytest.fixture(scope='module')
def ms() -> ModuleType:
    return load_operator_module('MicrostructureStatistics')


def stripes() -> np.ndarray:
    """Slabs 4 voxels thick every 10 along x, in a 40 x 12 x 8 volume."""
    v = np.zeros((40, 12, 8), dtype=bool)
    for x0 in range(3, 40, 10):
        v[x0:x0 + 4] = True
    return v


def test_random_voxels_match_theory(ms: ModuleType) -> None:
    # Independent voxels in the phase with probability p: S2 is p
    # at 0 and p^2 beyond, L(r) = p^(r + 1), and chords are geometric
    # with mean 1 / (1 - p)
    p = 0.3
    phase = np.random.default_rng(1).random((64, 64, 64)) < p
    sample = np.ones(phase.shape, bool)
    rows = ms.describe(phase, sample, (1.0, 1.0, 1.0), 6)
    assert rows['summary'][0, 0] == pytest.approx(p, abs=0.003)
    s2 = rows['s2']
    assert s2[0, 1] == pytest.approx(p, abs=0.003)
    np.testing.assert_allclose(s2[1:, 1:], p * p, atol=0.003)
    lineal = rows['lineal']
    q = rows['summary'][0, 0]  # this sample's fraction
    expected = np.power(q, np.arange(1, 5))[:, None] * np.ones(3)
    np.testing.assert_allclose(lineal[:4, 1:], expected, atol=0.001)
    np.testing.assert_allclose(rows['summary'][0, 1:4], 1 / (1 - p),
                               rtol=0.02)
    chords = rows['chords']
    expected = ((1 - p) * p ** np.arange(3))[:, None] * np.ones(3)
    np.testing.assert_allclose(chords[:3, 4:] / 100, expected, atol=0.01)


def test_stripes_and_the_edges_of_the_sample(ms: ModuleType) -> None:
    phase = stripes()
    sample = np.ones(phase.shape, bool)
    rows = ms.describe(phase, sample, (1.0, 1.0, 1.0), 10)
    summary = rows['summary'][0]
    assert summary[0] == pytest.approx(0.4)
    # Along x every chord is 4 long; along y and z the slabs reach both
    # faces, so no chord ends inside the volume
    assert summary[1] == 4 and summary[4] == 4 * 12 * 8
    assert np.isnan(summary[2]) and summary[5] == summary[6] == 0
    lineal = rows['lineal']
    # Per line, 4 runs of 4 hold 4 (4 - r) of the 40 - r segments
    r = np.arange(11)
    np.testing.assert_allclose(lineal[:, 1],
                               4 * np.maximum(4 - r, 0) / (40 - r))
    # Each axis reaches half its length: y 5, z 3 (NaN beyond)
    np.testing.assert_allclose(lineal[:6, 2], 0.4)
    np.testing.assert_allclose(lineal[:4, 3], 0.4)
    assert np.isnan(lineal[6:, 2]).all() and np.isnan(lineal[4:, 3]).all()
    s2 = rows['s2']
    np.testing.assert_allclose(s2[[0, 5, 10], 2], [0.4, 0.0, 0.4],
                               atol=1e-6)
    np.testing.assert_allclose(s2[:6, 3], 0.4, atol=1e-6)
    np.testing.assert_allclose(s2[:4, 4], 0.4, atol=1e-6)
    assert np.isnan(s2[4:, 4]).all() and np.isnan(s2[4:, 1]).all()
    # The same slabs across y instead: the columns follow the axes
    across_y = ms.describe(np.moveaxis(phase, 0, 1), np.ones((12, 40, 8),
                           bool), (1.0, 1.0, 1.0), 10)['s2']
    np.testing.assert_allclose(across_y[[5, 10], 3], [0.0, 0.4], atol=1e-6)
    np.testing.assert_allclose(across_y[:6, 2], 0.4, atol=1e-6)
    np.testing.assert_allclose(across_y[:4, 4], 0.4, atol=1e-6)
    # Chords along x: all 4 voxels long
    assert rows['chords'][3, 0] == 4
    assert rows['chords'][3, 4] == pytest.approx(100)

    # Outside the sample (NaN) counts for nothing: x 0 to 3 is outside,
    # so the slab at x 3 to 6 is cut and its chords are not counted, and
    # 15 of the 36 planes left are in the phase
    sample[:4] = False
    rows = ms.describe(phase, sample, (1.0, 1.0, 1.0), 10)
    assert rows['summary'][0, 4] == 3 * 12 * 8
    assert rows['summary'][0, 0] == pytest.approx(15 / 36)
    np.testing.assert_allclose(rows['s2'][:6, 3], 15 / 36, atol=1e-6)
    # Anisotropic voxels: distances in the spacing's units
    rows = ms.describe(phase, np.ones(phase.shape, bool), (0.5, 1.0, 1.0),
                       10)
    assert rows['summary'][0, 1] == 2.0
    # Distances in steps of the smallest spacing, as far as x reaches
    # (19 x 0.5); radial shells only as far as every axis reaches (z, 3)
    s2 = rows['s2']
    np.testing.assert_allclose(s2[:, 0], np.arange(20) * 0.5)
    assert np.isnan(s2[7:, 1]).all() and not np.isnan(s2[:7, 1]).any()
    # At distance 0 the radial S2 is the volume fraction
    assert s2[0, 1] == pytest.approx(0.4, abs=1e-6)
    assert s2[10, 2] == pytest.approx(0.4, abs=1e-6)
    np.testing.assert_allclose(rows['chords'][3, :4], [4, 2, 4, 4])


def test_weighting_removes_the_bias_toward_short_chords(
        ms: ModuleType) -> None:
    # Random voxels with p = 0.85: mean chord 1 / (1 - p) = 6.67, which
    # a short axis cuts often; unweighted, x gives about 5
    p = 0.85
    phase = np.random.default_rng(2).random((32, 64, 64)) < p
    rows = ms.describe(phase, np.ones(phase.shape, bool), (1.0, 1.0, 1.0),
                       4)
    np.testing.assert_allclose(rows['summary'][0, 1:4], 1 / (1 - p),
                               rtol=0.03)


def test_chords_end_inside_the_sample(ms: ModuleType) -> None:
    line = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1], bool)[None, None]
    sample = np.ones(line.shape, bool)
    # The first and last runs are cut by the ends of the line; the
    # others are weighted by the places they fit, with a gap on either
    # side, in the line of 11: 8 and 7
    length, weight = ms.chords(line, sample, 2)
    np.testing.assert_array_equal(length, [2, 3])
    np.testing.assert_allclose(weight, [1 / 8, 1 / 7])
    # Next to a voxel outside the sample, a run is cut too
    sample[0, 0, 5] = False
    assert ms.chords(line, sample, 2)[0].size == 0
    # In a sample run of its own, a chord fits as often as that run
    # allows: here a run of 6, 2 places for a chord of 3
    line = np.array([0, 1, 1, 1, 0, 0, np.nan, 0, 1, 1, 0], np.float32)
    phase = (line == 1)[None, None]
    sample = ~np.isnan(line)[None, None]
    length, weight = ms.chords(phase, sample, 2)
    np.testing.assert_array_equal(length, [3, 2])
    np.testing.assert_allclose(weight, [1 / 2, 1 / 1])


def test_operator(ms: ModuleType) -> None:
    v = np.where(stripes(), 2.0, 0.0).astype(np.float32)
    v[:4] = np.nan
    ds = Dataset({'scalars': np.asfortranarray(v)})
    op = load_operator_class(ms)

    def table(columns: list[str], data: np.ndarray,
              **kw: object) -> tuple[list[str], np.ndarray]:
        return columns, data
    with patch('tomviz.utils.make_spreadsheet', side_effect=table):
        result = op.transform(ds, threshold=1.0, max_distance=10)
        columns, summary = result['statistics']
        assert columns == ms.SUMMARY_COLUMNS
        assert summary[0, 0] == pytest.approx(15 / 36)
        _, below = op.transform(ds, threshold=1.0, phase='below',
                                max_distance=10)['statistics']
        assert below[0, 0] == pytest.approx(21 / 36)
        assert set(result) == {'statistics', 'two_point', 'lineal_path',
                               'chord_lengths'}
        op._operator_wrapper._canceled = True
        assert op.transform(ds) is None
        op._operator_wrapper._canceled = False
    with pytest.raises(RuntimeError, match='phase'):
        op.transform(ds, phase='pores')
