from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest

from utils import load_operator_class, load_operator_module

from tomviz_pipeline.dataset import LegacyDataset as Dataset


@pytest.fixture(scope='module')
def pc() -> ModuleType:
    return load_operator_module('ParticleContacts')


def row() -> np.ndarray:
    """Three 3^3 cubes in a row along y, touching face to face, inside a
    12^3 volume, and a fourth cube touching the third along one edge
    only."""
    v = np.zeros((12, 12, 12), dtype=np.uint16)
    v[2:5, 1:4, 2:5] = 1
    v[2:5, 4:7, 2:5] = 2
    v[2:5, 7:10, 2:5] = 3
    v[5:8, 10:12, 2:5] = 4  # shares only the edge x 5, y 10 with 3
    return v


def test_contacts(pc: ModuleType) -> None:
    pairs, area, normal, faces = pc.contacts(row(), (1.0, 1.0, 1.0))
    np.testing.assert_array_equal(pairs, [[1, 2], [2, 3]])
    np.testing.assert_allclose(area, [9, 9])
    np.testing.assert_allclose(faces, [9, 9])
    np.testing.assert_allclose(normal, [[0, 1, 0], [0, 1, 0]])
    # Anisotropic voxels: faces across y are dx dz
    _, area, normal, _ = pc.contacts(row(), (2.0, 0.5, 3.0))
    np.testing.assert_allclose(area, [9 * 6, 9 * 6])
    np.testing.assert_allclose(normal, [[0, 1, 0], [0, 1, 0]])
    # A flat contact across a tilted plane: the staircase of faces sums
    # to the plane's normal, from label 1 to label 2
    x, y, _ = np.indices((20, 20, 4))
    tilted = np.where(x + 2 * y < 25, 1, 2)
    pairs, area, normal, faces = pc.contacts(tilted, (1.0, 1.0, 1.0))
    np.testing.assert_array_equal(pairs, [[1, 2]])
    np.testing.assert_allclose(normal[0], np.array([1, 2, 0]) / np.sqrt(5))
    # Its area is the plane's: 4 deep, across 20 along x and 10 along
    # y; the staircase is larger by (1 + 2) / sqrt(5)
    assert area[0] == pytest.approx(4 * np.hypot(20, 10))
    assert faces[0] / area[0] == pytest.approx(3 / np.sqrt(5), rel=0.03)
    # With voxels twice as long along x, the same plane in physical
    # coordinates (x/2 + 2 y) has the normal (1, 4, 0): faces count by
    # their area
    _, _, normal, _ = pc.contacts(tilted, (2.0, 1.0, 1.0))
    np.testing.assert_allclose(normal[0], np.array([1, 4, 0]) / np.sqrt(17))
    normal = pc.contacts(tilted, (1.0, 1.0, 1.0))[2]
    # Reversed labels: the normal still points from the lower label
    _, _, flipped, _ = pc.contacts(3 - tilted, (1.0, 1.0, 1.0))
    np.testing.assert_allclose(flipped, -normal)
    # Labels too large to multiply into one key, and negative ones,
    # which are background
    big = np.where(tilted == 1, 3_000_000_000, 4_000_000_000)
    big[:, :, 0] = -5
    pairs, _, normal, _ = pc.contacts(big.astype(np.int64), (1.0, 1.0, 1.0))
    np.testing.assert_array_equal(pairs, [[3_000_000_000, 4_000_000_000]])
    np.testing.assert_allclose(normal[0], np.array([1, 2, 0]) / np.sqrt(5))
    assert pc.contacts(row(), (1.0, 1.0, 1.0), lambda: True) is None


def test_fabric(pc: ModuleType) -> None:
    values, direction, tensor = pc.fabric(np.array([[0, 1.0, 0],
                                                    [0, -1.0, 0]]))
    np.testing.assert_allclose(values, [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(direction, [0, 1, 0])
    np.testing.assert_allclose(tensor, [0, 1, 0, 0, 0, 0], atol=1e-12)
    # The direction's sign is fixed: its largest component positive
    # (eigh gives (-0.6, 0, -0.8) here)
    np.testing.assert_allclose(pc.fabric(np.array([[0.6, 0, 0.8]]))[1],
                               [0.6, 0, 0.8])
    # Off the diagonal: half the contacts along (1, 1, 0), half along z
    half = np.array([[1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
    values, direction, tensor = pc.fabric(-half)
    np.testing.assert_allclose(tensor, [0.25, 0.25, 0.5, 0.25, 0, 0],
                               atol=1e-12)
    # The six face directions alike: isotropic
    values, _, _ = pc.fabric(np.vstack([np.eye(3), -np.eye(3)]))
    np.testing.assert_allclose(values, 1 / 3)
    # Normals with no direction are left out
    values, _, _ = pc.fabric(np.array([[np.nan] * 3, [1.0, 0, 0]]))
    np.testing.assert_allclose(values, [1, 0, 0], atol=1e-12)
    assert np.isnan(pc.fabric(np.zeros((0, 3)))[0]).all()


def test_operator(pc: ModuleType) -> None:
    v = row()
    v[10:12, 5:7, 5:7] = 5  # alone, on the last x face
    v[0, 5:7, 8:10] = 6     # alone, on the first x face
    ds = Dataset({'scalars': np.asfortranarray(v)})
    ds.spacing = [1.0, 1.0, 2.0]
    op = load_operator_class(pc)

    def table(columns: list[str], data: np.ndarray,
              **kw: object) -> tuple[list[str], np.ndarray]:
        return columns, data
    with patch('tomviz.utils.make_spreadsheet', side_effect=table):
        result = op.transform(ds)
        columns, summary = result['contact_summary']
        row_ = dict(zip(columns, summary[0]))
        assert row_['Particles'] == 6 and row_['Contacts'] == 2
        # Coordination 1, 2, 1, 0, 0, 0; inside (not touching the
        # edge): particles 1, 2 and 3
        assert row_['Mean Coordination Number'] == pytest.approx(4 / 6)
        assert row_['Mean Coordination Number (inside)'] == \
            pytest.approx(4 / 3)
        assert row_['Fabric Eigenvalue 1'] == pytest.approx(1)
        columns, particles = result['particle_contacts']
        assert columns == pc.PARTICLE_COLUMNS
        np.testing.assert_array_equal(particles[:, 1], [1, 2, 1, 0, 0, 0])
        np.testing.assert_allclose(particles[:, 2], [18, 36, 18, 0, 0, 0])
        np.testing.assert_array_equal(particles[:, 3], [0, 0, 0, 1, 1, 1])
        _, contacts = result['contacts']
        np.testing.assert_allclose(contacts[:, 2:4], [[18, 18], [18, 18]])

        # Floating-point labels work; fractions are refused
        floats = Dataset({'scalars': np.asfortranarray(v, np.float32)})
        assert op.transform(floats)['contacts'][1].shape == (2, 7)
        for bad in (0.5, np.inf):
            floats.active_scalars = np.asfortranarray(v + bad, np.float32)
            with pytest.raises(RuntimeError, match='label map'):
                op.transform(floats)
        # A particle's contact area is that of its contacts' planes
        x, y, _ = np.indices((20, 20, 4))
        tilted = Dataset({'scalars': np.asfortranarray(
            np.where(x + 2 * y < 25, 1, 2).astype(np.uint8))})
        particles = op.transform(tilted)['particle_contacts'][1]
        np.testing.assert_allclose(particles[:, 2], 4 * np.hypot(20, 10))
        op._operator_wrapper._canceled = True
        assert op.transform(ds) is None
        op._operator_wrapper._canceled = False
