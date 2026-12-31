"""Align Slices, Even Out Shading, Correct Viewing Angle and the stripe filter,
on a porous block that is damaged as a FIB-SEM scan is."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from tomviz_pipeline.dataset import LegacyDataset as Dataset

from utils import load_operator_class, load_operator_module

align = load_operator_module('AlignSlices')
N, COUNT, EDGE = 180, 36, 30


@pytest.fixture(scope='module')
def block() -> np.ndarray:
    """Round pores in a solid, with room to move at the sides."""
    noise = np.random.default_rng(3).standard_normal(
        (N + 2 * EDGE, N + 2 * EDGE, COUNT)).astype(np.float32)
    field = gaussian_filter(noise, 2.5)
    return np.where(field > -0.7 * field.std(), 200, 60).astype(np.float32)


def shifts(jump: float = 3.0, drift: float = 0.0) -> np.ndarray:
    out = np.random.default_rng(5).normal(0, jump, (COUNT, 2))
    out += drift * np.arange(COUNT)[:, None]
    return out - out[0]


def damaged(block: np.ndarray, shift: np.ndarray,
            turn: np.ndarray | None = None) -> np.ndarray:
    random = np.random.default_rng(7)
    turn = np.zeros(COUNT) if turn is None else turn
    out = np.stack([align.moved(block[:, :, i], turn[i], shift[i],
                                block.shape[:2])[EDGE:-EDGE, EDGE:-EDGE]
                    for i in range(COUNT)], -1)
    return np.asfortranarray(np.clip(out + random.normal(0, 15, out.shape), 0,
                                     255).astype(np.uint8))


def run(name: str, scan: np.ndarray, **parameters) -> tuple[Dataset, dict]:
    dataset = Dataset({'Scan': scan})
    dataset.spacing = (10.0, 10.0, 20.0)
    out = load_operator_class(load_operator_module(name)).transform(
        dataset, **parameters)
    return dataset, out


def moves(out: dict) -> np.ndarray:
    return np.column_stack([out['moves'].columns[c]
                            for c in align.COLUMNS[1:]])


def test_jumps_are_removed(block: np.ndarray,
                           capsys: pytest.CaptureFixture) -> None:
    shift = shifts()
    dataset, out = run('AlignSlices', damaged(block, shift))
    off = moves(out)[:, :2] + shift
    assert np.abs(np.diff(off, axis=0)).max() < 0.4
    # What is left is the slant that so few pores have by chance
    assert np.abs(off).max() < 2.5
    new = dataset.active_scalars
    assert new.dtype == np.uint8 and new.shape[2] == COUNT
    assert 0.8 * N < new.shape[0] < N
    said = capsys.readouterr().out
    assert 'matched up to' in said and 'moved by' in said


def test_slices_that_show_nothing(block: np.ndarray) -> None:
    shift = shifts()
    scan = damaged(block, shift)
    scan[:, :, 20:22] = 100
    with pytest.warns(UserWarning, match='2 slices match no other one'):
        _, out = run('AlignSlices', scan)
    off = np.delete(moves(out)[:, :2] + shift, (20, 21), 0)
    assert np.abs(moves(out)).max() < 30 and np.abs(off).max() < 2.5


def test_turned_sections(block: np.ndarray) -> None:
    turn = np.radians(np.random.default_rng(1).normal(0, 2, COUNT))
    turn -= turn[0]
    _, out = run('AlignSlices', damaged(block, shifts(), turn), most_turn=10)
    off = moves(out)[:, 2] + np.degrees(turn)
    assert np.abs(np.diff(off)).max() < 0.4
    # So few pores also twist a little by chance
    assert np.abs(off).max() < 4 < np.degrees(np.ptp(turn))


def test_a_level_edge_stops_the_drift(block: np.ndarray) -> None:
    shift = shifts(1.0)
    # The structure slants, and only the edge shows that it is no drift
    slanted = np.stack([np.roll(block[:, :, i], i // 3, 1)
                        for i in range(COUNT)], -1)
    slanted[:, EDGE + 140:] = 255
    scan = damaged(slanted, shift)
    away = {}
    for marker in ('none', 'y'):
        _, out = run('AlignSlices', scan, area_y=(0, 125), marker=marker,
                     marker_x=(10, 170), marker_y=(120, 160))
        away[marker] = np.abs((moves(out)[:, :2] + shift)[:, 1]).max()
    assert away['none'] > 7 and away['y'] < 1.5


def test_keeping_the_drift(block: np.ndarray) -> None:
    _, out = run('AlignSlices', damaged(block, shifts(0.0, 0.3)),
                 drift='keep')
    assert np.abs(moves(out)[:, :2]).max() < 1.0


def test_shading_is_evened_out(block: np.ndarray) -> None:
    scan = damaged(block, shifts(0.0)).astype(np.float32)
    y = np.linspace(-1, 1, N)
    shade = np.exp(0.35 * y - 0.1 * y ** 2)[None, :, None]
    flicker = np.random.default_rng(2).uniform(0.9, 1.1, COUNT)
    dataset, _ = run('EvenOutShading', scan * shade * flicker)
    solid = scan > 150

    def spread(a: np.ndarray, axis: tuple[int, ...]) -> float:
        means = np.nanmean(np.where(solid, a, np.nan), axis)
        return float(means.std() / means.mean())

    before = scan * shade * flicker
    assert spread(before, (0, 2)) > 0.15
    assert spread(dataset.active_scalars, (0, 2)) < 0.02
    assert spread(dataset.active_scalars, (0, 1)) < 0.01


def test_viewing_angle() -> None:
    dataset, _ = run('CorrectViewingAngle', np.zeros((4, 4, 4), order='F'),
                     angle=55.0)
    assert dataset.spacing == pytest.approx((10, 12.21, 20), abs=0.01)


def test_stripes_are_removed(block: np.ndarray) -> None:
    clean = damaged(block, shifts(0.0))[:, :, :2].astype(np.float32)
    stripes = 25 * np.random.default_rng(4).standard_normal((N, 1, 2))
    dataset, _ = run('TV_Filter', clean + stripes.astype(np.float32),
                     Niter=20)

    def curtains(a: np.ndarray) -> float:
        rest = (a - clean).mean(1)
        return float((rest - gaussian_filter(rest, (8, 0))).std())

    assert curtains(clean + stripes) > 20
    assert curtains(dataset.active_scalars) < 8


def test_cubic_voxels() -> None:
    x, y, z = np.meshgrid(np.arange(20), np.arange(30), np.arange(12),
                          indexing='ij')
    # Straight lines in all directions, so that what is right is known
    scan = (x + 0.5) * 10 + (y + 0.5) * 12 * 2 + (z + 0.5) * 20 * 3
    for size, shape in ((10, (20, 36, 24)), (20, (10, 18, 12))):
        dataset = Dataset({'A': np.asfortranarray(scan.astype(np.float32)),
                           'B': np.asfortranarray(scan.astype(np.uint16))})
        dataset.spacing = (10, 12, 20)
        load_operator_class(load_operator_module(
            'MakeVoxelsCubic')).transform(dataset, size=size)
        assert tuple(dataset.spacing) == (size,) * 3
        i, j, k = np.indices(shape)
        right = (i + 0.5 + (j + 0.5) * 2 + (k + 0.5) * 3) * size
        # Larger voxels are averages of whole old ones, so not quite on it
        for name, within in (('A', 0.01 if size == 10 else 2), ('B', 3)):
            out = dataset.scalars(name)
            assert out.shape == shape
            assert np.abs(out - right)[2:-2, 2:-2, 2:-2].max() < within
