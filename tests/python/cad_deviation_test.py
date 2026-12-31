from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest

from utils import load_operator_class, load_operator_module

from tomviz_pipeline.dataset import LegacyDataset as Dataset


@pytest.fixture(scope='module')
def cd() -> ModuleType:
    return load_operator_module('CADDeviation')


def quads(corners: list[list[tuple[float, float, float]]],
          outward: list[tuple[float, float, float]]) -> np.ndarray:
    """Two triangles for each quad (its corners in order around it),
    wound counterclockwise seen from the outward side."""
    triangles = []
    for quad, out in zip(corners, outward):
        q = np.array(quad, dtype=float)
        for t in (q[[0, 1, 2]], q[[0, 2, 3]]):
            n = np.cross(t[1] - t[0], t[2] - t[0])
            triangles.append(t if n @ out > 0 else t[[0, 2, 1]])
    return np.array(triangles)


def box(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The 12 triangles of an axis-aligned box."""
    faces, outward = [], []
    for k in range(3):
        i, j = [a for a in range(3) if a != k]
        for side, at in ((-1, lo[k]), (1, hi[k])):
            quad = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = np.empty(3)
                p[k], p[i], p[j] = at, (lo, hi)[u][i], (lo, hi)[v][j]
                quad.append(tuple(p))
            faces.append(quad)
            outward.append(tuple(side * np.eye(3)[k]))
    return quads(faces, outward)


def box_distance(p: np.ndarray, lo: np.ndarray,
                 hi: np.ndarray) -> np.ndarray:
    """The exact signed distance to a box."""
    q = np.abs(p - (lo + hi) / 2) - (hi - lo) / 2
    return np.linalg.norm(np.maximum(q, 0), axis=1) + \
        np.minimum(q.max(axis=1), 0)


def l_prism() -> np.ndarray:
    """An L in xy (the unit squares at (0, 0), (1, 0) and (0, 1)),
    1 deep in z: concave along the edge x = y = 1."""
    outline = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    faces, outward = [], []
    for a, b in zip(outline, outline[1:] + outline[:1]):
        faces.append([(*a, 0), (*b, 0), (*b, 1), (*a, 1)])
        d = np.subtract(b, a)
        outward.append((d[1], -d[0], 0))
    for z, out in ((0, (0, 0, -1)), (1, (0, 0, 1))):
        for square in ([(0, 0), (1, 0), (1, 1), (0, 1)],
                       [(1, 0), (2, 0), (2, 1), (1, 1)],
                       [(0, 1), (1, 1), (1, 2), (0, 2)]):
            faces.append([(*c, z) for c in square])
            outward.append(out)
    return quads(faces, outward)


def write_stl(path: Path, triangles: np.ndarray, binary: bool,
              normals: np.ndarray) -> None:
    if binary:
        record = np.zeros(len(triangles), np.dtype([
            ('normal', '<f4', 3), ('vertices', '<f4', (3, 3)),
            ('attribute', '<u2')]))
        record['normal'], record['vertices'] = normals, triangles
        path.write_bytes(b'\0' * 80 + len(triangles).to_bytes(4, 'little') +
                         record.tobytes())
    else:
        lines = ['solid test']
        for t, n in zip(triangles, normals):
            lines += [f'facet normal {n[0]} {n[1]} {n[2]}', 'outer loop']
            lines += [f'vertex {v[0]} {v[1]} {v[2]}' for v in t]
            lines += ['endloop', 'endfacet']
        path.write_text('\n'.join(lines + ['endsolid test']))


def test_read_stl(cd: ModuleType, tmp_path: Path) -> None:
    triangles = box(np.zeros(3), np.array([1.0, 2, 3]))
    normals = np.cross(triangles[:, 1] - triangles[:, 0],
                       triangles[:, 2] - triangles[:, 0])
    # One facet wound the wrong way, its stored normal right
    stored = triangles.copy()
    stored[0] = stored[0][[0, 2, 1]]
    for binary in (True, False):
        path = tmp_path / f'box{binary}.stl'
        write_stl(path, stored, binary, normals)
        np.testing.assert_allclose(cd.read_stl(str(path)), triangles)
    (tmp_path / 'bad.stl').write_text('solid nothing\nendsolid nothing')
    with pytest.raises(RuntimeError, match='not an STL'):
        cd.read_stl(str(tmp_path / 'bad.stl'))


def test_box_distances_are_exact(cd: ModuleType) -> None:
    lo, hi = np.array([1.0, 2, 3]), np.array([11.0, 6, 5])
    mesh = cd.Mesh(box(lo, hi), 0.5)
    # Inside, outside, past edges and corners, and far away
    points = np.random.default_rng(0).uniform(-10, 25, (4000, 3))
    np.testing.assert_allclose(mesh.signed_distance(points, chunk=1000),
                               box_distance(points, lo, hi), atol=1e-9)
    assert mesh.signed_distance(points, lambda: True) is None


def test_concave_edge_and_corner_signs(cd: ModuleType) -> None:
    mesh = cd.Mesh(l_prism(), 0.25)
    points = np.array([
        [0.9, 0.9, 0.5],    # inside, nearest the concave edge
        [1.1, 1.1, 0.5],    # outside, in the notch, between two faces
        [1.1, 1.1, 1.05],   # outside, nearest the top edge y = 1
        [1.5, 1.5, 0.5],    # outside, in the middle of the notch
        [0.5, 0.5, 0.9],    # inside, nearest the top
    ])
    np.testing.assert_allclose(mesh.signed_distance(points), [
        -np.sqrt(0.02), 0.1, np.sqrt(0.0125), 0.5, -0.1])


def winding(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """The winding number of a closed mesh around each point (1 inside,
    0 outside), from the solid angles of its triangles (Van Oosterom
    and Strackee)."""
    a, b, c = (triangles[None, :, i] - points[:, None] for i in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
    det = np.einsum('ptk,ptk->pt', a, np.cross(b, c))
    div = la * lb * lc + np.einsum('ptk,ptk->pt', a, b) * lc + \
        np.einsum('ptk,ptk->pt', a, c) * lb + \
        np.einsum('ptk,ptk->pt', b, c) * la
    return np.arctan2(det, div).sum(axis=1) / (2 * np.pi)


def needle() -> np.ndarray:
    """A sharp pyramid: a 1 x 1 base, the tip 6 above it, one side split
    in three at the tip so that the tip's triangles are uneven."""
    base = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    tip = np.array([0.5, 0.5, 6])
    triangles = [base[[0, 2, 1]], base[[0, 3, 2]]]
    for i in range(4):
        a, b = base[i], base[(i + 1) % 4]
        if i == 0:
            for t in np.linspace(0, 1, 4)[:-1]:
                u = np.linspace(0, 1, 4)[np.searchsorted(
                    np.linspace(0, 1, 4), t) + 1]
                triangles.append(np.array([a + t * (b - a),
                                           a + u * (b - a), tip]))
        else:
            triangles.append(np.array([a, b, tip]))
    return np.array(triangles)


def blob() -> np.ndarray:
    """A bumpy closed surface of about 2000 triangles."""
    from skimage.measure import marching_cubes
    g = np.linspace(-1.5, 1.5, 24)
    x, y, z = np.meshgrid(g, g, g, indexing='ij')
    f = x ** 2 + y ** 2 + z ** 2 + 0.3 * np.sin(4 * x) * np.cos(3 * y)
    vertices, faces, _, _ = marching_cubes(f, 1.0, spacing=(g[1] - g[0],) * 3)
    triangles = vertices[faces]
    # Wound outward: a positive volume
    volume = np.linalg.det(triangles).sum()
    return triangles if volume > 0 else triangles[:, [0, 2, 1]]


@pytest.mark.parametrize('shape', ['needle', 'blob'])
def test_distances_against_brute_force(cd: ModuleType, shape: str) -> None:
    triangles = needle() if shape == 'needle' else blob()
    mesh = cd.Mesh(triangles, 0.1)
    rng = np.random.default_rng(1)
    lo, hi = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    points = rng.uniform(lo - 1, hi + 1, (600, 3))
    signed = mesh.signed_distance(points)
    # Every point against every triangle
    every = np.repeat(np.arange(len(mesh.triangles))[None], len(points), 0)
    _, d, _ = mesh._nearest_on(np.repeat(points, every.shape[1], 0),
                               every.ravel())
    np.testing.assert_allclose(np.abs(signed),
                               d.reshape(every.shape).min(axis=1),
                               atol=1e-12)
    inside = winding(points, mesh.triangles) > 0.5
    np.testing.assert_array_equal(signed < 0, inside)


def test_a_crowd_of_samples_does_not_hide_the_nearest(
        cd: ModuleType) -> None:
    # A large triangle 1 below the point, sampled about every 0.6, and
    # 100 tiny triangles 1.05 above it: their samples are nearer than
    # any of the large triangle's, but the large triangle is nearer
    big = np.array([[[-20.0, -20, 0], [20, -20, 0], [0, 20, 0]]])
    rng = np.random.default_rng(3)
    corner = [0, 0, 2.05] + rng.uniform(-0.3, 0.3, (100, 1, 3)) * [1, 1, 0]
    tiny = corner + rng.uniform(-0.01, 0.01, (100, 3, 3))
    mesh = cd.Mesh(np.concatenate([big, tiny]), 1.0)
    distance = mesh.signed_distance(np.array([[0.0, 0, 1]]))
    assert abs(distance[0]) == pytest.approx(1)


def test_kabsch_never_mirrors(cd: ModuleType) -> None:
    source = np.random.default_rng(2).normal(size=(50, 3))
    rotation, _ = cd._kabsch(source, source * [-1, 1, 1], np.ones(50))
    assert np.linalg.det(rotation) == pytest.approx(1)


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_fit_finds_the_orientation(cd: ModuleType, axis: int) -> None:
    # An L of unequal arms, 3 x 2 x 0.5: one way to fit it on itself
    triangles = l_prism() * [1.5, 1, 0.5]
    mesh = cd.Mesh(triangles, 0.1)
    # The part: the model's samples, turned 180 degrees about an axis
    turn = np.diag(np.where(np.arange(3) == axis, 1.0, -1.0))
    part = mesh.samples @ turn.T + [3.0, -2, 1]
    rotation, shift, error = cd.place(mesh, part, mesh.sample_area,
                                      'best fit')
    assert error < 1e-6
    np.testing.assert_allclose(rotation, turn.T, atol=1e-6)


def rotation_z() -> np.ndarray:
    return np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])


def test_operator(cd: ModuleType, tmp_path: Path) -> None:
    v = np.zeros((40, 32, 24), dtype=np.float32)
    v[5:35, 6:26, 4:20] = 1
    # The part's surface lies half a voxel out from its voxels: a model
    # 1 smaller on every side is 1 inside it
    lo, hi = np.array([5.5, 6.5, 4.5]), np.array([33.5, 24.5, 18.5])
    op = load_operator_class(cd)

    def table(columns: list[str], data: np.ndarray,
              **kw: object) -> tuple[list[str], np.ndarray]:
        return columns, data

    def run(triangles: np.ndarray, **kw: object) -> tuple[dict, Dataset]:
        path = tmp_path / 'model.stl'
        write_stl(path, triangles, True,
                  np.cross(triangles[:, 1] - triangles[:, 0],
                           triangles[:, 2] - triangles[:, 0]))
        ds = Dataset({'scalars': np.asfortranarray(v)})
        with patch('tomviz.utils.make_spreadsheet', side_effect=table):
            return op.transform(ds, model_file=str(path), **kw), ds

    result, ds = run(box(lo, hi), alignment='none', tolerance=0.5)
    columns, summary = result['deviation_summary']
    row = dict(zip(columns, summary[0]))
    # Faces 1 apart; the part's corners, cut off by marching cubes, lie
    # farther from the model's: (5, 6, 3.5) from (5.5, 6.5, 4.5)
    assert row['Median'] == pytest.approx(1) and row['Minimum'] == \
        pytest.approx(1)
    assert row['Maximum'] == pytest.approx(np.sqrt(1.5))
    assert row['Within Tolerance (%)'] == 0
    # The automatic threshold is halfway between the gray values
    assert cd.compare(v, box(lo, hi), (1.0, 1.0, 1.0), None, 'none',
                      0)['threshold'] == 0.5
    # The deviation at voxels around the surface, NaN elsewhere: across
    # the face z = 4.5 of the model, half a voxel in and out
    deviation = ds.scalars(cd.ARRAY_NAME)
    assert ds.active_name != cd.ARRAY_NAME
    assert deviation[20, 15, 3] == pytest.approx(1.5)
    assert deviation[20, 15, 4] == pytest.approx(0.5)
    assert np.isnan(deviation[20, 15, 12]) and np.isnan(deviation[0, 0, 0])
    _, histogram = result['deviation_histogram']
    assert histogram[:, 1].sum() == pytest.approx(100)

    # Moved, centers bring it back; turned and moved, the fit does, and
    # gives where the model lies in the volume; scale as given
    moved = box(lo, hi) + [100.0, -50, 7]
    result, _ = run(moved, alignment='centers', tolerance=0.5)
    assert result['deviation_summary'][1][0, 8] == pytest.approx(1, abs=1e-6)
    turned = box(lo, hi) @ rotation_z().T + [100.0, -50, 7]
    result, _ = run(turned / 10, alignment='best fit', model_scale=10.0)
    assert result['deviation_summary'][1][0, 8] == pytest.approx(1, abs=1e-3)
    placement = result['model_placement'][1]
    back = turned[0, 0] @ placement[:, 1:4].T + placement[:, 4]
    corners = box(lo, hi).reshape(-1, 3)
    assert np.linalg.norm(corners - back, axis=1).min() < 1e-3

    # Voxels half as large: everything in half, the deviation too
    v_half = Dataset({'scalars': np.asfortranarray(v)})
    v_half.spacing = [0.5, 0.5, 0.5]
    path = tmp_path / 'half.stl'
    half = box(lo, hi) * 0.5
    write_stl(path, half, True, np.cross(half[:, 1] - half[:, 0],
                                         half[:, 2] - half[:, 0]))
    with patch('tomviz.utils.make_spreadsheet', side_effect=table):
        result = op.transform(v_half, model_file=str(path),
                              alignment='none')
    assert result['deviation_summary'][1][0, 8] == pytest.approx(0.5)
    assert v_half.scalars(cd.ARRAY_NAME)[20, 15, 3] == pytest.approx(0.75)

    with pytest.raises(RuntimeError, match='STL'):
        op.transform(Dataset({'scalars': np.asfortranarray(v)}))
    op._operator_wrapper._canceled = True
    assert run(box(lo, hi))[0] is None
    op._operator_wrapper._canceled = False
