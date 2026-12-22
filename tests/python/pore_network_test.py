from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest

from utils import load_operator_class, load_operator_module

from tomviz_pipeline.dataset import LegacyDataset as Dataset


@pytest.fixture(scope='module')
def pn() -> ModuleType:
    return load_operator_module('PoreNetwork')


def dumbbell() -> tuple[np.ndarray, int]:
    """Two spherical pores of radius 6 at x 10 and 29, joined by a
    cylinder of radius 2 along x, split at x = 20 into pores 1 and 2,
    mirror images of each other around x = 19.5;
    pore 3, a cube in the first corner, and pore 4, on the last x face
    only, reach the edge. Also the number
    of voxels in the cylinder's cross-section."""
    x, y, z = np.indices((40, 21, 21))
    r2 = (y - 10) ** 2 + (z - 10) ** 2
    space = ((x - 10) ** 2 + r2 <= 36) | ((x - 29) ** 2 + r2 <= 36)
    space |= (x >= 10) & (x <= 29) & (r2 <= 4)
    labels = np.where(space, np.where(x < 20, 1, 2), 0)
    labels[0:2, 0:2, 0:2] = 3
    labels[-2:, 2:4, 2:4] = 4
    return labels, int(np.count_nonzero(r2[0] <= 4))


def test_dumbbell(pn: ModuleType) -> None:
    labels, section = dumbbell()
    rows = pn.network(labels, (1.0, 1.0, 1.0))
    pores, throats = rows['pores'], rows['throats']
    np.testing.assert_array_equal(pores[:, 0], [1, 2, 3, 4])
    np.testing.assert_array_equal(throats[:, :2], [[1, 2]])
    # A flat interface across x: its area is its faces'
    np.testing.assert_allclose(throats[0, 2:4], section)
    # The middle of the cylinder is 2 to 3 voxel steps from the solid
    assert 4 <= throats[0, 4] <= 6
    # Each sphere's largest ball lies inside its own pore: the
    # inscribed and the extended diameters agree
    assert 11 <= pores[0, 3] <= 14 and pores[0, 3] == pores[1, 3]
    np.testing.assert_allclose(pores[:2, 4], pores[:2, 3])
    # Mirror images around x = 19.5 (each center pulled toward the
    # middle by its stub of the cylinder), apart along x only
    assert pores[0, 5] + pores[1, 5] == pytest.approx(39)
    assert throats[0, 5] == pytest.approx(pores[1, 5] - pores[0, 5])
    np.testing.assert_allclose(pores[:2, 6:8], 10)
    np.testing.assert_array_equal(pores[:, 8], [1, 1, 0, 0])
    np.testing.assert_array_equal(pores[:, 9], [0, 0, 1, 1])
    volume = np.count_nonzero(labels == 1)
    assert pores[0, 1] == volume
    assert pores[0, 2] == pytest.approx(np.cbrt(6 * volume / np.pi))
    summary = rows['summary'][0]
    assert summary[0] == pytest.approx(np.count_nonzero(labels) /
                                       labels.size)
    np.testing.assert_allclose(summary[1:5], [4, 1, 1 / 2, 1])
    assert summary[5] == pytest.approx(pores[:, 3].mean())
    assert summary[6] == throats[0, 4]
    # Voxels twice as long along x: lengths and volumes follow, the
    # faces across x keep their area
    length = throats[0, 5]
    rows = pn.network(labels, (2.0, 1.0, 1.0))
    assert rows['throats'][0, 2] == section
    assert rows['throats'][0, 5] == pytest.approx(2 * length)
    assert rows['pores'][0, 1] == 2 * volume
    assert pn.network(labels, (1.0, 1.0, 1.0), lambda: True) is None


def test_diameters(pn: ModuleType) -> None:
    # A channel 9 x 9 across, inside solid walls, in three pores along
    # x: pore 1 is a slice 2 thick between 2 and 3
    v = np.zeros((22, 11, 11), dtype=np.int32)
    v[1:21, 1:10, 1:10] = 2
    v[12:21, 1:10, 1:10] = 3
    v[10:12, 1:10, 1:10] = 1
    pores = pn.network(v, (1.0, 1.0, 1.0))['pores']
    # Its own largest ball reaches 1 voxel to its neighbors; centered in
    # it, the largest ball in the pore space reaches 5 to the walls
    assert pores[0, 3] == 2 and pores[0, 4] == 10
    # Distances follow the spacing: with voxels 5 long along x, the
    # nearest solid is along y or z, not the fewest voxels away
    box = np.zeros((9, 21, 21), dtype=bool)
    box[1:8, 1:20, 1:20] = True
    assert pn.distance_to_solid(box, np.array([5.0, 1, 1])).max() == 10
    assert pn.network(box + 0, (5.0, 1.0, 1.0))['pores'][0, 3] == 20


def test_tilted_interface_and_no_solid(pn: ModuleType) -> None:
    # Two pores filling the volume, across a tilted plane, labeled with
    # numbers too large to multiply into one key
    x, y, _ = np.indices((20, 20, 4))
    labels = np.where(x + 2 * y < 25, 3_000_000_000, 4_000_000_000)
    rows = pn.network(labels, (1.0, 1.0, 1.0))
    throats = rows['throats']
    np.testing.assert_array_equal(throats[:, :2],
                                  [[3_000_000_000, 4_000_000_000]])
    # The plane's area: 4 deep, across 20 along x and 10 along y; the
    # staircase of faces is larger by (1 + 2) / sqrt(5)
    assert throats[0, 2] == pytest.approx(4 * np.hypot(20, 10))
    assert throats[0, 3] / throats[0, 2] == pytest.approx(3 / np.sqrt(5),
                                                          rel=0.03)
    # No solid: no distance to it
    assert np.isnan(throats[0, 4]) and np.isnan(rows['pores'][:, 4]).all()
    assert np.isfinite(rows['pores'][:, 3]).all()
    # A V-shaped interface: its faces across x point both ways and
    # cancel, leaving the 20 x 4 it covers across y
    v = np.where(y < 3 + np.abs(x - 9.5), 1, 2)
    throats = pn.network(v, (1.0, 1.0, 1.0))['throats']
    assert throats[0, 2] == pytest.approx(80) and throats[0, 3] > 120
    # One pore filling the volume has nothing around it
    assert np.isnan(pn.network(np.ones((4, 4, 4), int),
                               (1.0, 1.0, 1.0))['pores'][0, 3])
    # Stopped, the pores' own balls are not measured
    assert pn.inscribed(v.astype(np.int32), np.ones(3), lambda: True) is None


def test_throat_at_its_narrower_side(pn: ModuleType) -> None:
    # The throat between pores 1 and 2 is as wide as the narrower of
    # the two voxels that meet: 2, not 3
    labels = np.array([1, 1, 2, 2])[:, None, None]
    distance = np.array([1, 3, 2, 1], np.float32)[:, None, None]
    pairs, area, faces, radius = pn.throats(labels, 2, distance, np.ones(3))
    np.testing.assert_array_equal(pairs, [[1, 2]])
    assert area[0] == 1 and faces[0] == 1 and radius[0] == 2


def test_operator(pn: ModuleType) -> None:
    labels, _ = dumbbell()
    ds = Dataset({'scalars': np.asfortranarray(labels.astype(np.uint16))})
    op = load_operator_class(pn)

    def table(columns: list[str], data: np.ndarray,
              **kw: object) -> tuple[list[str], np.ndarray]:
        return columns, data
    with patch('tomviz.utils.make_spreadsheet', side_effect=table):
        result = op.transform(ds)
        assert result['pores'][0] == pn.PORE_COLUMNS
        assert result['throats'][1].shape == (1, 6)
        assert result['network_summary'][1][0, 1] == 4
        for bad in (0.5, np.inf):
            floats = Dataset({'scalars': np.asfortranarray(labels + bad)})
            with pytest.raises(RuntimeError, match='label map'):
                op.transform(floats)
        op._operator_wrapper._canceled = True
        assert op.transform(ds) is None
        op._operator_wrapper._canceled = False
