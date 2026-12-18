import threading
from types import ModuleType
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from utils import load_operator_class, load_operator_module

from tomviz_pipeline.dataset import LegacyDataset as Dataset


@pytest.fixture(scope='module')
def tf() -> ModuleType:
    return load_operator_module('TortuosityFactor')


def foam(shape: tuple[int, int, int], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return ndimage.gaussian_filter(rng.random(shape), 2) > 0.5


def system(m: np.ndarray) -> tuple[np.ndarray, csr_matrix, np.ndarray]:
    """The diffusion through the network m along axis 0, assembled as a
    sparse matrix: the index of each voxel of m, the matrix, and the
    right-hand side."""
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
    return index, matrix.tocsr(), rhs


def direct(tf: ModuleType, phase: np.ndarray) -> tuple[float, np.ndarray]:
    """The same diffusion along axis 0, solved directly: D_eff / D and the
    concentration."""
    m = tf.through(phase)
    _, matrix, rhs = system(m)
    c = np.zeros(m.shape)
    c[m] = spsolve(matrix, rhs)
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
        result = op.transform(ds, axis='y', backend='cpu')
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
        _, table = op.transform(ds, phase='above', axis='z',
                                backend='cpu')['tortuosity_factor']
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


def gpu_or_skip(tf: ModuleType) -> Any:
    """A GPU solver on a WebGPU device made directly, so that a bug shows
    as a failure rather than as "no GPU" and a skip."""
    from tomviz.projectors import webgpu
    wgpu = pytest.importorskip('wgpu')
    try:
        adapter = webgpu.candidate_adapters(wgpu)[0]
    except RuntimeError as e:
        pytest.skip(str(e))
    return tf.GpuSolver(webgpu.WebGPUBackprojector(adapter))


def test_gpu_against_a_direct_solve(tf: ModuleType,
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = gpu_or_skip(tf)
    phase = foam((30, 26, 22))
    d, c = direct(tf, phase)
    for axis in range(3):
        result = tf.diffuse(np.moveaxis(phase, 0, axis), axis, threads=4,
                            gpu=gpu)
        assert result['D'] == pytest.approx(d, rel=1e-5)
        assert result['mismatch'] < 1e-3
        np.testing.assert_allclose(
            np.moveaxis(result['concentration'], axis, 0), c, atol=1e-4)
    # About as many iterations as in float64
    assert result['iterations'] <= 1.5 * tf.diffuse(phase)['iterations']
    # One float32 solve, alone, twice over: it reaches its target in the
    # residual of the same system in float64 (to about 1e-3, where float32
    # still follows the target)
    m = tf.through(phase)
    _, matrix, _ = system(m)
    rhs = np.random.default_rng(1).random(m.shape, dtype=np.float32) * m
    gpu.load(tf._flags(m, tf._bonds(m)))
    for _ in range(2):
        e, iterations = gpu.solve(rhs, 1e-3, 10 ** 4, lambda r: True)
        e = e.reshape(m.shape)
        assert not e[~m].any()
        assert np.linalg.norm(matrix @ e[m] - rhs[m]) <= \
            1e-3 * np.linalg.norm(rhs[m])
        assert iterations < 200
    gpu.release()
    # Each float32 solve reaches its target: with a loose one, two solves
    solves: list[float] = []
    solve = gpu.solve
    monkeypatch.setattr(gpu, 'solve',
                        lambda *a: (solves.append(a[1]), solve(*a))[1])
    monkeypatch.setattr(tf, 'INNER_TOLERANCE', 1e-2)
    monkeypatch.setattr(tf, 'CHUNK', 5)
    shown: list[float] = []
    assert tf.diffuse(phase, gpu=gpu, progress=shown.append)['D'] == \
        pytest.approx(d, rel=1e-5)
    # Then perhaps one more, for the fluxes alone
    assert solves[:2] == [1e-2, 1e-2] and len(solves) <= 3
    # The float32 estimates between the float64 residuals never show as a
    # step back
    assert shown == sorted(shown) and len(shown) > 10
    monkeypatch.undo()
    # One slice: the inlet and the outlet on the same voxels
    layer = np.zeros((1, 12, 10), dtype=bool)
    layer[0, 2:9, 3:7] = layer[0, 0, 0] = True
    assert tf.diffuse(layer, gpu=gpu)['D'] == pytest.approx(layer.mean())
    # Channels and a dead end, in chunks of 2 iterations
    monkeypatch.setattr(tf, 'CHUNK', 2)
    channels = np.zeros((30, 12, 12), dtype=bool)
    channels[:, 2, 2] = channels[:, 7, 5] = True
    channels[10, 2, 3:9] = True
    result = tf.diffuse(channels, gpu=gpu)
    assert channels.mean() / result['D'] == pytest.approx(66 / 60)
    calls: list[float] = []
    assert tf.diffuse(phase, progress=calls.append, gpu=gpu,
                      should_stop=lambda: len(calls) > 2) is None
    assert 0 <= min(calls) and max(calls) <= 1
    assert calls == sorted(calls)
    with pytest.raises(tf.NotConverged, match='converge'):
        tf.diffuse(phase, max_iterations=5, gpu=gpu)
    # Two solves at once, as from two pipelines, wait for each other
    from concurrent.futures import ThreadPoolExecutor
    phases = [phase, foam((36, 26, 22), seed=3)]
    with ThreadPoolExecutor(2) as pool:
        both = list(pool.map(lambda p: tf.diffuse(p, gpu=gpu)['D'], phases))
    assert both == pytest.approx([tf.diffuse(p)['D'] for p in phases],
                                 rel=1e-4)
    gpu.max_binding = 4 * phase.size - 4
    with pytest.raises(tf.DoesNotFit, match='too large'):
        tf.diffuse(phase, gpu=gpu)


def test_gpu_sums(tf: ModuleType) -> None:
    gpu = gpu_or_skip(tf)
    layer = np.zeros((1, 12, 10), dtype=bool)
    layer[0, 2:9, 3:7] = True
    # Larger than one sweep of all the workgroups, and one slice
    for phase in (foam((80, 60, 60)), layer):
        m = tf.through(phase)
        _, matrix, _ = system(m)
        r = np.random.default_rng(2).random(m.shape, dtype=np.float32) * m
        gpu.load(tf._flags(m, tf._bonds(m)))
        gpu.device.queue.write_buffer(gpu.buffers[2], 0, r.ravel())
        rz, _, _, rr = gpu._run(('start', 'first'))
        gpu.release()
        r = r[m].astype(np.float64)
        assert rr == pytest.approx((r * r).sum(), rel=1e-5)
        assert rz == pytest.approx((r * r / matrix.diagonal()).sum(),
                                   rel=1e-5)


class Broken:
    """A GPU solver that fails as it starts, or gives a correction."""
    description = 'GPU: broken'

    def __init__(self, error: Exception | None = None,
                 value: float = 0) -> None:
        self.error = error
        self.value = value
        self.lock = threading.Lock()

    def load(self, flags: np.ndarray) -> None:
        if self.error is not None:
            raise self.error

    def solve(self, rhs: np.ndarray, tolerance: float, max_iterations: int,
              watch: Any) -> tuple[np.ndarray, int]:
        return np.full(rhs.size, self.value, np.float32), 1

    def release(self) -> None:
        pass


def test_gpu_failure(tf: ModuleType) -> None:
    ds = Dataset({'scalars': np.asfortranarray(
        np.where(foam((16, 14, 12)), 0.2, 0.9), dtype=np.float32)})
    op = load_operator_class(tf)
    expected = tf.diffuse(ds.active_scalars < 0.5)['D']
    for error, forgotten in ((RuntimeError('lost'), 1),
                             (tf.DoesNotFit('too large'), 0)):
        with patch('tomviz.utils.make_spreadsheet',
                   side_effect=lambda columns, data: (columns, data)), \
                patch.object(tf, 'forget_gpu') as forget, \
                patch.object(tf, 'choose_solver',
                             return_value=(Broken(error), 'GPU: broken')):
            # Automatic: the CPU takes over and says why
            _, table = op.transform(ds)['tortuosity_factor']
            assert table[0, 1] == pytest.approx(expected)
            assert str(error) in op.progress.message
            assert forget.call_count == forgotten
            with pytest.raises(type(error), match=str(error)):
                op.transform(ds, backend='gpu')
    phase = foam((12, 10, 10))
    with pytest.raises(RuntimeError, match='non-finite'):
        tf.diffuse(phase, gpu=Broken(value=np.nan))
    with pytest.raises(RuntimeError, match='stopped improving'):
        tf.diffuse(phase, gpu=Broken())
    assert tf.choose_solver('cpu') == (None, 'CPU')
    with pytest.raises(RuntimeError, match='Unknown backend'):
        op.transform(ds, backend='tpu')
