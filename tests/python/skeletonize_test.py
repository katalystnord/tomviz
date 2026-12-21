from types import ModuleType

import numpy as np
import pytest

from utils import load_operator_class, load_operator_module

from tomviz_pipeline.dataset import LegacyDataset as Dataset


@pytest.fixture(scope='module')
def sk() -> ModuleType:
    return load_operator_module('Skeletonize')


def rod(shape: tuple[int, int, int], axis: int, radius: float,
        center: tuple[float, float]) -> np.ndarray:
    """A cylinder through the whole volume along axis."""
    grid = np.indices(shape)
    across = [grid[i] - c for i, c in zip(
        [i for i in range(3) if i != axis], center)]
    return across[0] ** 2 + across[1] ** 2 <= radius ** 2


def test_rod_and_cross(sk: ModuleType) -> None:
    # A rod ending inside the volume: one branch with two end points, as
    # long as the rod less about its radius at each end
    a = np.zeros((60, 30, 30), dtype=bool)
    a[10:50] = rod((40, 30, 30), 0, 4, (15, 15))
    skeleton, table, *_ = sk.skeletonize(a)
    assert len(table) == 1 and table[0, 3] == 2
    assert 30 < table[0, 1] < 40
    assert 7.5 < table[0, 2] < 10  # diameter 8 (up to a voxel more)
    assert (skeleton == sk.END).sum() == 2
    np.testing.assert_allclose(table[0, 4:], (29.5, 15, 15), atol=1)
    # Two rods crossing: four branches from an end to a junction
    b = np.zeros((41, 41, 21), dtype=np.uint8)
    b[4:37, 16:25, 6:15] = 7
    b[16:25, 4:37, 6:15] = 7
    skeleton, table, *_ = sk.skeletonize(b)
    assert len(table) == 4 and (table[:, 3] == 1).all()
    assert (abs(table[:, 1] - 11.5) < 1).all()
    assert (skeleton == sk.JUNCTION).any()
    # Twice the voxel size along every axis: twice as long and thick
    _, scaled, *_ = sk.skeletonize(a, (2.0, 2.0, 2.0))
    np.testing.assert_allclose(scaled[:, 1:3],
                               2 * sk.skeletonize(a)[1][:, 1:3])


def test_loop_diagonal_and_empty(sk: ModuleType) -> None:
    # A ring: one closed branch, no end points, 2 pi R long (voxel steps
    # read a few percent long on curves)
    z, y, x = np.indices((42, 42, 13))
    ring = np.hypot(np.hypot(z - 21, y - 21) - 15, x - 6) <= 3
    skeleton, table, *_ = sk.skeletonize(ring)
    assert len(table) == 1 and table[0, 3] == 0
    assert 1 < table[0, 1] / (2 * np.pi * 15) < 1.06
    # A diagonal line of single voxels: steps of sqrt(3)
    d = np.zeros((20, 20, 20), dtype=bool)
    d[np.arange(2, 18), np.arange(2, 18), np.arange(2, 18)] = True
    _, table, *_ = sk.skeletonize(d)
    np.testing.assert_allclose(table[0, 1], 15 * np.sqrt(3))
    _, table, *_ = sk.skeletonize(d, (1.0, 1.0, 2.0))  # steps of sqrt(6)
    np.testing.assert_allclose(table[0, 1], 15 * np.sqrt(6))
    np.testing.assert_allclose(table[0, 4:], (9.5, 9.5, 19))
    # A square ring one voxel thin: its corners thin to diagonal steps,
    # and the loop is closed
    square = np.zeros((14, 14, 5), dtype=bool)
    square[2:13, 2:13, 2] = True
    square[3:12, 3:12, 2] = False
    _, table, *_ = sk.skeletonize(square)
    np.testing.assert_allclose(table[:, [1, 3]], [[32 + 4 * np.sqrt(2), 0]])
    # A T: three arms, each to the one junction voxel
    t = np.zeros((30, 30, 5), dtype=bool)
    t[3:27, 15, 2] = t[15, 15:27, 2] = True
    skeleton, table, *_ = sk.skeletonize(t)
    assert (skeleton == sk.JUNCTION).sum() == 1
    np.testing.assert_allclose(np.sort(table[:, 1]),
                               [10, 10 + np.sqrt(2), 11 + np.sqrt(2)])
    # A lasso: a loop leaving and returning to one junction counts both
    # steps into it
    t[25:, 15, 2] = t[15, 25:, 2] = False
    t[24, 15:25, 2] = t[15:25, 24, 2] = True
    skeleton, table, *_ = sk.skeletonize(t)
    assert (skeleton == sk.JUNCTION).sum() == 1
    np.testing.assert_allclose(np.sort(table[:, 1]),
                               [11 + np.sqrt(2), 28 + 4 * np.sqrt(2)])
    skeleton, table, *_ = sk.skeletonize(np.zeros((5, 5, 5)))
    assert not skeleton.any() and table.shape == (0, len(sk.COLUMNS))
    for bad in ({'mask': np.zeros((5, 5))},
                {'mask': d, 'spacing': (1, 0, 1)}):
        with pytest.raises(ValueError):
            sk.skeletonize(**bad)


def test_review_cases(sk: ModuleType) -> None:
    # scikit-image's thinning loses a bar 4 voxels square; it is
    # recovered by trimming a face
    bar = np.zeros((40, 20, 20), dtype=bool)
    bar[5:35, 8:12, 8:12] = True
    _, table, recovered, points = sk.skeletonize(bar)
    assert len(table) == 1 and recovered == 1 and points == 0
    assert table[0, 1] > 20
    # Lengths do not depend on the voxels' order: the same network
    # mirrored gives the same lengths
    b = np.zeros((41, 41, 21), dtype=bool)
    b[4:37, 16:25, 6:15] = b[16:25, 4:37, 6:15] = True
    b[16:25, 16:25, 2:19] = True
    lengths = [np.sort(sk.skeletonize(m)[1][:, 1])
               for m in (b, b[::-1], b[:, ::-1], b[..., ::-1])]
    for other in lengths[1:]:
        np.testing.assert_allclose(other, lengths[0])
    # An object filling the volume: background is outside it
    _, table, *_ = sk.skeletonize(np.ones((31, 11, 11), dtype=bool))
    assert 10.5 < table[:, 2].max() < 13


def test_operator(sk: ModuleType) -> None:
    a = np.zeros((60, 30, 30), dtype=np.uint8)
    a[10:50] = rod((40, 30, 30), 0, 4, (15, 15))
    ds = Dataset({'scalars': np.asfortranarray(a)})
    op = load_operator_class(sk)
    out = op.transform(ds)
    np.testing.assert_array_equal(out['skeleton'].active_scalars,
                                  sk.skeletonize(a)[0])
    assert out['branches'] is not None
    np.testing.assert_array_equal(ds.active_scalars, a)  # left alone
    op._operator_wrapper._canceled = True
    assert op.transform(ds) is None
