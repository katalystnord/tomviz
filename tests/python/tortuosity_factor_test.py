from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from utils import load_operator_class, load_operator_module

from tomviz_pipeline.dataset import LegacyDataset as Dataset


@pytest.fixture(scope='module')
def tf() -> ModuleType:
    return load_operator_module('TortuosityFactor')


def foam(shape: tuple[int, int, int], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return ndimage.gaussian_filter(rng.random(shape), 2) > 0.5


def direct(tf: ModuleType, phase: np.ndarray) -> tuple[float, np.ndarray]:
    """The same diffusion along axis 0, assembled as a sparse matrix and
    solved directly: D_eff / D and the concentration."""
    m = tf.through(phase)
    index = np.full(m.shape, -1)
    index[m] = np.arange(m.sum())
    rows, cols, values = [], [], []
    for a in range(3):
        here, there = [slice(None)] * 3, [slice(None)] * 3
        here[a], there[a] = slice(None, -1), slice(1, None)
        bond = m[tuple(here)] & m[tuple(there)]
        i, j = index[tuple(here)][bond], index[tuple(there)][bond]
        rows += [i, j, i, j]
        cols += [j, i, i, j]
        values += [-np.ones(i.size)] * 2 + [np.ones(i.size)] * 2
    ends = [index[0][m[0]], index[-1][m[-1]]]
    rows += ends
    cols += ends
    values += [np.full(e.size, 2.0) for e in ends]
    size = int(m.sum())
    matrix = coo_matrix((np.concatenate(values), (np.concatenate(rows),
                         np.concatenate(cols))), shape=(size, size))
    rhs = np.zeros(size)
    rhs[ends[0]] = 2
    c = np.zeros(m.shape)
    c[m] = spsolve(matrix.tocsr(), rhs)
    flux = 2 * (1 - c[0][m[0]]).sum()
    return flux * m.shape[0] / (m.shape[1] * m.shape[2]), c


def test_known_answers(tf: ModuleType) -> None:
    # A full block: no tortuosity at all
    full = tf.diffuse(np.ones((20, 15, 10), dtype=bool))
    assert full['D'] == pytest.approx(1)
    np.testing.assert_allclose(full['concentration'][:, 0, 0],
                               1 - (np.arange(20) + 0.5) / 20, atol=1e-6)
    # Two straight channels and a dead end, which carries no flux: tau is
    # the phase over the channels alone
    phase = np.zeros((30, 12, 12), dtype=bool)
    phase[:, 2, 2] = phase[:, 7, 5] = True
    phase[10, 2, 3:9] = True
    phase[5, 9:11, 9] = True  # not connected at all
    phase[20, 3, 3] = True  # touches a channel along an edge only
    result = tf.diffuse(phase, threads=3)
    assert phase.mean() / result['D'] == pytest.approx(69 / 60)
    assert result['percolating'] == 66
    assert not result['concentration'][5, 9:11, 9].any()
    assert result['concentration'][20, 3, 3] == 0
    # No path through
    blocked = phase.copy()
    blocked[15] = False
    assert tf.diffuse(blocked)['D'] == 0


def test_against_a_direct_solve(tf: ModuleType) -> None:
    phase = foam((30, 26, 22))
    d, c = direct(tf, phase)
    for axis in range(3):
        result = tf.diffuse(np.moveaxis(phase, 0, axis), axis, threads=4)
        assert result['D'] == pytest.approx(d, rel=1e-5)
        assert result['mismatch'] < 1e-3
        np.testing.assert_allclose(
            np.moveaxis(result['concentration'], axis, 0), c, atol=1e-4)
    calls = []
    assert tf.diffuse(phase, progress=calls.append,
                      should_stop=lambda: len(calls) > 2) is None
    assert 0 <= min(calls) and max(calls) <= 1
    with pytest.raises(tf.NotConverged, match='converge'):
        tf.diffuse(phase, max_iterations=5)


def test_operator(tf: ModuleType) -> None:
    phase = foam((24, 20, 20), seed=1)
    volume = np.asfortranarray(np.where(phase, 0.2, 0.9), dtype=np.float32)
    volume[0, 0, 0] = np.nan
    ds = Dataset({'scalars': volume})
    ds.spacing = [2.0, 2.0, 2.0]
    op = load_operator_class(tf)
    with patch('tomviz.utils.make_spreadsheet',
               side_effect=lambda columns, data: (columns, data)):
        result = op.transform(ds, axis='y')
        columns, table = result['tortuosity_factor']
        row = dict(zip(columns, table[0]))
        mask = volume < 0.5
        d = tf.diffuse(mask, 1)['D']
        # The NaN voxel is in neither phase
        assert row['Volume Fraction'] == pytest.approx(
            (phase.sum() - phase[0, 0, 0]) / phase.size)
        assert row['Tortuosity Factor'] == pytest.approx(mask.mean() / d)
        assert row['Relative Effective Diffusivity'] == pytest.approx(d)
        assert 0 < row['Percolating Volume Fraction'] <= mask.mean()
        child = result['concentration']
        assert child.active_name == 'Concentration'
        assert child.active_scalars.shape == volume.shape
        # The other phase, along z
        _, table = op.transform(ds, phase='above',
                                axis='z')['tortuosity_factor']
        solid = volume >= 0.5
        assert table[0, 2] == pytest.approx(solid.mean())
        assert table[0, 1] == pytest.approx(tf.diffuse(solid, 2)['D'])
        # No path through: an infinite tortuosity factor; no phase at all:
        # none
        blocked = np.ones((8, 8, 8), np.float32)
        blocked[:, 2, 2] = 0
        blocked[4] = 1
        _, table = op.transform(Dataset({'scalars': blocked}))[
            'tortuosity_factor']
        assert table[0, 0] == np.inf and table[0, 1] == 0
        _, table = op.transform(Dataset({'scalars': np.ones(
            (8, 8, 8), np.float32)}))['tortuosity_factor']
        assert np.isnan(table[0, 0]) and table[0, 2] == 0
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
        op.transform(ds, phase='pores')
