from types import ModuleType
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import scipy.ndimage

from utils import load_operator_class, load_operator_module

from tomviz_pipeline.dataset import LegacyDataset as Dataset


@pytest.fixture(scope='module')
def lt() -> ModuleType:
    return load_operator_module('LocalThickness')


def shapes() -> dict[str, tuple[np.ndarray, float]]:
    """A plate, a rod with a rounded end and a ball, and their
    thicknesses in voxels."""
    z, y, x = np.mgrid[:40, :40, :40]
    rod = (y - 20) ** 2 + (x - 20) ** 2
    return {
        'plate': (np.abs(z - 20) < 5, 10.0),  # 9 voxels: rounds up
        'rod': ((rod < 36) & (z > 5) | (rod + (z - 6) ** 2 < 36), 12.0),
        'ball': ((z - 20) ** 2 + rod < 15 ** 2, 30.0),
    }


def by_definition(mask: np.ndarray) -> np.ndarray:
    """The diameter of the largest ball holding each voxel, one voxel at a
    time."""
    d2 = np.rint(scipy.ndimage.distance_transform_edt(mask) ** 2)
    centers, k = np.argwhere(mask), d2[mask]
    out = np.zeros(mask.shape)
    for p in np.argwhere(mask):
        out[tuple(p)] = 2 * np.sqrt(k[((centers - p) ** 2).sum(1) < k].max())
    return out


@pytest.mark.parametrize('name', ['plate', 'rod', 'ball'])
def test_shapes(lt: ModuleType, name: str) -> None:
    mask, thickness = shapes()[name]
    got = lt.local_thickness(mask)
    assert got.dtype == np.float32
    assert np.all(got[~mask] == 0)
    np.testing.assert_allclose(got[mask], thickness)


def test_matches_the_definition(lt: ModuleType) -> None:
    rng = np.random.default_rng(0)
    for sigma in (1.5, 3.0):
        f = scipy.ndimage.gaussian_filter(rng.random((22, 26, 20)), sigma)
        mask = f > np.median(f)
        mask[:, :, :2] = True  # touching the edges of the array
        mask[-2:] = True
        np.testing.assert_allclose(lt.local_thickness(mask),
                                   by_definition(mask), rtol=1e-6)


def test_only_the_largest_balls_are_painted(lt: ModuleType) -> None:
    """Balls inside a neighbour's ball are dropped: a plate keeps its
    middle plane, a ball a few percent of its voxels."""
    def ridge(mask: np.ndarray) -> np.ndarray:
        d2 = np.rint(scipy.ndimage.distance_transform_edt(mask) ** 2)
        d2 = d2.astype(np.int32)
        return lt._ridge(d2, *lt._lattice(int(d2.max())))

    plate = shapes()['plate'][0]
    middle = np.zeros_like(plate)
    middle[20] = True
    np.testing.assert_array_equal(ridge(plate), middle)
    ball = shapes()['ball'][0]
    assert ridge(ball).sum() < 0.05 * ball.sum()


def test_exact_squared_distances(lt: ModuleType) -> None:
    f = scipy.ndimage.gaussian_filter(
        np.random.default_rng(2).random((30, 20, 25)), 2)
    mask = f > np.median(f)
    expected = np.rint(scipy.ndimage.distance_transform_edt(mask) ** 2)
    np.testing.assert_array_equal(lt._squared_distances(mask), expected)


def test_progress_stop_and_limits(lt: ModuleType,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
    mask = shapes()['ball'][0]
    seen: list[float] = []
    lt.local_thickness(mask, progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == pytest.approx(1.0)
    # Stopped at once: before painting starts.
    seen.clear()
    assert lt.local_thickness(mask, progress=seen.append,
                              should_stop=lambda: True) is None
    assert max(seen) < 0.1
    # Stopped while painting, after some of the balls.
    monkeypatch.setattr(lt, 'CHUNK', 1)
    calls: list[int] = []

    def later() -> bool:
        calls.append(1)
        return len(calls) > 30

    assert lt.local_thickness(mask, should_stop=later) is None
    monkeypatch.undo()

    assert not lt.local_thickness(np.zeros((4, 5, 6), bool)).any()
    with pytest.raises(ValueError, match='No voxel lies outside'):
        lt.local_thickness(np.ones((4, 5, 6), bool))
    with pytest.raises(ValueError, match='3D'):
        lt.local_thickness(np.ones((4, 5), bool))
    monkeypatch.setattr(lt, 'MAX_RADIUS', 10)
    with pytest.raises(lt.TooMuchWork, match='30 voxels thick'):
        lt.local_thickness(mask)
    monkeypatch.setattr(lt, 'MAX_WRITES', 1000)
    with pytest.raises(lt.TooMuchWork, match='Crop the volume'):
        lt.local_thickness(shapes()['plate'][0])


def test_operator(lt: ModuleType) -> None:
    ball, thickness = shapes()['ball']
    # A thin plate beside the ball: 3 voxels thick, measured 4.
    plate = np.zeros_like(ball)
    plate[1:4] = True
    mask = ball | plate
    expected = np.where(ball, 0.5 * thickness, 0.5 * 4.0)[mask]
    # Grey shapes on a noisy background, voxels 0.5 wide.
    noise = np.random.default_rng(1).uniform(0, 0.4, mask.shape)
    ds = Dataset({'scalars': np.asfortranarray(np.where(mask, 1.0, noise))})
    ds.spacing = [0.5, 0.5, 0.5]
    op = load_operator_class(lt)
    with patch('tomviz.utils.make_spreadsheet',
               side_effect=lambda columns, data: (columns, data)):
        out = op.transform(ds, backend='cpu')
    child = out['thickness_map'].active_scalars
    np.testing.assert_allclose(child[mask], expected)
    assert np.all(child[~mask] == 0)
    columns, data = out['thickness']
    assert columns[0] == 'Mean Thickness'
    np.testing.assert_allclose(
        data, [[expected.mean(), expected.std(), 15.0]], rtol=1e-6)

    # The pores: everything outside the shapes.
    with patch('tomviz.utils.make_spreadsheet'):
        pores = op.transform(ds, phase='below')['thickness_map']
    np.testing.assert_array_equal(
        pores.active_scalars,
        0.5 * lt.local_thickness(~mask))

    # Values at the threshold belong to the structure, not the pores.
    with patch('tomviz.utils.make_spreadsheet'):
        np.testing.assert_array_equal(
            op.transform(ds, threshold=1.0)['thickness_map'].active_scalars,
            child)
        np.testing.assert_array_equal(
            op.transform(ds, threshold=1.0,
                         phase='below')['thickness_map'].active_scalars,
            pores.active_scalars)

    ds.spacing = [0.5, 0.5, 1.0]
    with pytest.raises(RuntimeError, match='cubic voxels'):
        op.transform(ds)
    ds.spacing = [0.5, 0.5, 0.5]
    with pytest.raises(ValueError, match='phase'):
        op.transform(ds, phase='inside')
    op._operator_wrapper._canceled = True
    assert op.transform(ds) is None


def gpu_or_skip() -> Any:
    """A WebGPU device, made directly as webgpu_test does, so that a bug
    shows as a failure rather than as "no GPU" and a skip."""
    from tomviz.projectors import webgpu
    wgpu = pytest.importorskip('wgpu')
    try:
        adapter = webgpu.candidate_adapters(wgpu)[0]
    except RuntimeError as e:
        pytest.skip(str(e))
    return webgpu.WebGPUBackprojector(adapter)


def test_gpu_painting_matches_cpu(lt: ModuleType,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
    painter = lt.GpuPainter(gpu_or_skip())
    f = scipy.ndimage.gaussian_filter(
        np.random.default_rng(4).random((30, 26, 22)), 1.2)
    mask = f > np.median(f)
    expected = lt.local_thickness(mask)
    np.testing.assert_array_equal(
        lt.local_thickness(mask, painter=painter), expected)
    # Slabs of 8 slices, and dispatches of a few centers and offsets.
    painter.max_binding = 4 * 26 * 22 * 8
    monkeypatch.setattr(lt, 'MAX_GROUPS', 3)
    seen: list[float] = []
    np.testing.assert_array_equal(
        lt.local_thickness(mask, painter=painter, progress=seen.append),
        expected)
    assert seen == sorted(seen) and seen[-1] == pytest.approx(1.0)
    calls: list[int] = []

    def later() -> bool:
        calls.append(1)
        return len(calls) > 40

    assert lt.local_thickness(mask, painter=painter,
                              should_stop=later) is None


def test_gpu_painting_does_not_depend_on_order(lt: ModuleType) -> None:
    painter = lt.GpuPainter(gpu_or_skip())
    mask = shapes()['ball'][0]
    painted: dict[str, np.ndarray] = {}

    def paint(*args: Any, **kwargs: Any) -> None:
        shape, centers, groups, *rest = args
        painted['forward'] = lt.GpuPainter.paint(painter, *args, **kwargs)
        painted['reversed'] = lt.GpuPainter.paint(
            painter, shape, centers, groups[::-1], *rest, **kwargs)

    painter.paint = paint
    lt.local_thickness(mask, painter=painter)
    np.testing.assert_array_equal(painted['reversed'], painted['forward'])


def test_choosing_the_painter(lt: ModuleType,
                              monkeypatch: pytest.MonkeyPatch) -> None:
    assert lt.choose_painter('cpu') == (None, 'CPU')
    with pytest.raises(ValueError, match='backend'):
        lt.choose_painter('fast')

    def no_gpu() -> None:
        raise RuntimeError('no WebGPU device found')

    monkeypatch.setattr(lt, 'gpu_backprojector', no_gpu)
    assert lt.choose_painter('auto') == (
        None, 'CPU (no WebGPU device found)')
    with pytest.raises(RuntimeError, match='No GPU available'):
        lt.choose_painter('gpu')

    gpu = gpu_or_skip()
    monkeypatch.setattr(lt, 'gpu_backprojector', lambda: gpu)
    painter, where = lt.choose_painter('gpu')
    assert isinstance(painter, lt.GpuPainter) and where == gpu.description
    assert lt.choose_painter('gpu')[0] is painter  # kept with the device

    # A device whose painting fails the self-test is not used, and that
    # is remembered with the device.
    for broken in ('shader', 'values'):
        gpu = gpu_or_skip()
        monkeypatch.setattr(lt, 'gpu_backprojector', lambda: gpu)
        with monkeypatch.context() as m:
            if broken == 'shader':
                m.setattr(lt, 'PAINT_SHADER', 'not WGSL')
            else:  # compiles, but paints wrong values
                m.setattr(lt.GpuPainter, 'paint',
                          lambda self, shape, *args, **kwargs:
                          np.zeros(shape, np.float32))
            painter, where = lt.choose_painter('auto')
        assert painter is None and where.startswith('CPU (')
        assert isinstance(gpu.thickness_painter, str)
        assert lt.choose_painter('auto')[0] is None
    assert 'self-test' in where


def test_problems_that_do_not_suit_the_gpu(lt: ModuleType) -> None:
    painter = lt.GpuPainter(gpu_or_skip())
    mask = shapes()['ball'][0]  # balls up to 31 voxels wide
    painter.max_binding = 4 * 40 * 40 - 1  # not one slice
    with pytest.raises(lt.DoesNotFit, match='slice'):
        lt.local_thickness(mask, painter=painter)
    painter.max_binding = 16 * 1000  # not the largest ball's offsets
    with pytest.raises(lt.DoesNotFit, match='largest balls'):
        lt.local_thickness(mask, painter=painter)
    painter.max_binding = 1 << 26
    with pytest.raises(lt.DoesNotFit, match='enough of them'):
        with pytest.MonkeyPatch.context() as m:
            m.setattr(lt, 'MAX_SLAB_OVERHEAD', 0.5)
            lt.local_thickness(mask, painter=painter)


def test_operator_finishes_on_the_cpu_when_the_gpu_fails(
        lt: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    mask = shapes()['ball'][0]
    ds = Dataset({'scalars': np.asfortranarray(mask.astype(np.float32))})
    ds.spacing = [1.0, 1.0, 1.0]
    expected = lt.local_thickness(mask)

    class Broken:
        """Fails as wgpu does: its errors are not RuntimeErrors."""

        def __init__(self, error: Exception) -> None:
            self.error = error

        def paint(self, *args: object, **kwargs: object) -> None:
            raise self.error

    forgotten: list[int] = []
    monkeypatch.setattr(lt, 'forget_gpu', lambda: forgotten.append(1))
    op = load_operator_class(lt)
    for error, forget in ((Exception('device lost'), [1]),
                          (lt.DoesNotFit('too large'), [])):
        forgotten.clear()
        monkeypatch.setattr(lt, 'choose_painter',
                            lambda backend: (Broken(error), 'GPU: test'))
        with patch('tomviz.utils.make_spreadsheet'):
            out = op.transform(ds)
        np.testing.assert_array_equal(out['thickness_map'].active_scalars,
                                      expected)
        assert forgotten == forget and str(error) in op.progress.message
    with patch('tomviz.utils.make_spreadsheet'), \
            pytest.raises(Exception, match='too large'):
        op.transform(ds, backend='gpu')
