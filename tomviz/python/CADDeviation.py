"""How far a scanned part's surface lies from its CAD model, read from
an STL file: the signed distance from each point of the part's surface
to the model's, positive where the part has material outside the model
and negative where material is missing.

The part's surface is the isosurface of the volume at a threshold, by
default ISO-50 (halfway between the mean gray values of the background
and the material, split by Otsu's threshold), found by marching cubes,
so its points lie between voxels. Distances to the model are exact:
for each point, the nearest of the model's triangles, found through a
KD-tree of points sampled at most a voxel apart on them, with a bound
that widens the search when a nearer triangle could have been missed.
The sign comes from the angle-weighted pseudo-normal at the nearest
point (Baerentzen and Aanaes, IEEE TVCG 11, 243, 2005), which is right
at edges and corners, concave ones too, for a closed model.

The model is placed as is, centered on the part, or fitted to it: its
principal axes matched to the part's, in each of the four orientations
they allow, and refined by iterative closest points; the best fit is
kept. Fitting puts the part where it agrees best with the model, as
inspection software does; missing or extra material pulls on the fit.

The results are the deviation as a new array of the volume, defined in
a band of voxels around the part's surface (NaN elsewhere), for
coloring a contour of the part; a summary table; a histogram; and the
fitted placement.
"""

from typing import Callable

import os

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

SUMMARY_COLUMNS = ['Surface Points', 'Mean', 'Standard Deviation', 'RMS',
                   'Minimum', 'Maximum', 'Mean Absolute', '5th Percentile',
                   'Median', '95th Percentile', 'Within Tolerance (%)',
                   'Tolerance']
PLACEMENT_COLUMNS = ['Row', 'X', 'Y', 'Z', 'Translation']
ARRAY_NAME = 'Deviation from CAD'
# Threads for the KD-tree queries
THREADS = min(8, os.cpu_count() or 1)


def read_stl(path: str) -> np.ndarray:
    """The triangles (n, 3, 3) of a binary or ASCII STL file, each
    wound counterclockwise seen from outside: a facet whose stored
    normal points the other way is flipped."""
    data = open(path, 'rb').read()
    count = int.from_bytes(data[80:84], 'little') if len(data) >= 84 else -1
    if len(data) == 84 + 50 * count:
        record = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)),
                           ('attribute', '<u2')])
        facets = np.frombuffer(data, record, count, offset=84)
        normals = facets['normal'].astype(float)
        triangles = facets['vertices'].astype(float)
    else:
        words = data.decode('ascii', errors='replace').split()
        try:
            at = [i for i, w in enumerate(words) if w == 'vertex']
            triangles = np.array([words[i + 1:i + 4] for i in at],
                                 dtype=float).reshape(-1, 3, 3)
            at = [i for i, w in enumerate(words) if w == 'normal']
            normals = np.array([words[i + 1:i + 4] for i in at],
                               dtype=float).reshape(-1, 3)
        except ValueError:
            raise RuntimeError(f'{path} is not an STL file') from None
        if len(normals) != len(triangles) or not len(triangles):
            raise RuntimeError(f'{path} is not an STL file')
    wound = np.cross(triangles[:, 1] - triangles[:, 0],
                     triangles[:, 2] - triangles[:, 0])
    flip = np.einsum('ij,ij->i', wound, normals) < 0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    return triangles


class Mesh:
    """A triangle mesh for exact, signed distances."""

    def __init__(self, triangles: np.ndarray, step: float) -> None:
        """triangles (n, 3, 3), outward wound; step: the largest distance
        between sample points, about a voxel."""
        from scipy.spatial import cKDTree

        edge1 = triangles[:, 1] - triangles[:, 0]
        edge2 = triangles[:, 2] - triangles[:, 0]
        cross = np.cross(edge1, edge2)
        twice_area = np.linalg.norm(cross, axis=1)
        keep = twice_area > 1e-12 * max(twice_area.max(initial=0), 1e-300)
        if not keep.any():
            raise RuntimeError('The CAD model has no triangles with an area')
        triangles, cross = triangles[keep], cross[keep]
        self.triangles = triangles
        self.area = 0.5 * np.linalg.norm(cross, axis=1)
        self.normal = cross / (2 * self.area[:, None])
        self._pseudo_normals()
        # Pieces of the triangles no longer than step on any side: every
        # point of a triangle is within step of a piece's centroid
        pieces, parent = triangles, np.arange(len(triangles))
        while True:
            sides = np.linalg.norm(pieces - pieces[:, [1, 2, 0]], axis=2)
            longest = sides.argmax(axis=1)
            split = sides[np.arange(len(pieces)), longest] > step
            if not split.any():
                break
            done, todo = pieces[~split], pieces[split]
            k = longest[split]
            # Rotate each so that its longest side runs from corner 0 to 1
            order = (k[:, None] + np.arange(3)) % 3
            todo = np.take_along_axis(todo, order[:, :, None], axis=1)
            middle = 0.5 * (todo[:, 0] + todo[:, 1])
            halves = np.concatenate([
                np.stack([todo[:, 0], middle, todo[:, 2]], axis=1),
                np.stack([middle, todo[:, 1], todo[:, 2]], axis=1)])
            pieces = np.concatenate([done, halves])
            parent = np.concatenate([parent[~split], parent[split],
                                     parent[split]])
        self.parent = parent
        self.samples = pieces.mean(axis=1)
        # Every point of a piece is within this of its centroid
        self.cover = float(np.linalg.norm(
            pieces - self.samples[:, None], axis=2).max())
        self.sample_area = 0.5 * np.linalg.norm(np.cross(
            pieces[:, 1] - pieces[:, 0], pieces[:, 2] - pieces[:, 0]), axis=1)
        self.tree = cKDTree(self.samples)

    def _pseudo_normals(self) -> None:
        """Angle-weighted normals of the corners and summed normals of
        the edges, for each triangle's corners 0, 1, 2 and edges 01,
        02, 12."""
        t = self.triangles
        corners = t.reshape(-1, 3)
        _, vertex = np.unique(np.round(corners, 9), axis=0,
                              return_inverse=True)
        vertex = vertex.reshape(-1, 3)
        angle = np.empty((len(t), 3))
        for c in range(3):
            u = t[:, (c + 1) % 3] - t[:, c]
            v = t[:, (c + 2) % 3] - t[:, c]
            cos = np.einsum('ij,ij->i', u, v) / (
                np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
            angle[:, c] = np.arccos(np.clip(cos, -1, 1))
        n_vertices = vertex.max() + 1
        at_vertex = np.zeros((n_vertices, 3))
        for i in range(3):
            at_vertex[:, i] = np.bincount(
                vertex.ravel(), (angle * self.normal[:, i:i + 1]).ravel(),
                n_vertices)
        self.corner_normal = at_vertex[vertex]          # (n, 3, 3)
        pairs = np.stack([vertex[:, [0, 1]], vertex[:, [0, 2]],
                          vertex[:, [1, 2]]], axis=1)   # (n, 3, 2)
        pairs = np.sort(pairs, axis=2).reshape(-1, 2)
        _, edge = np.unique(pairs, axis=0, return_inverse=True)
        n_edges = edge.max() + 1
        at_edge = np.zeros((n_edges, 3))
        repeated = np.repeat(self.normal, 3, axis=0)
        for i in range(3):
            at_edge[:, i] = np.bincount(edge, repeated[:, i], n_edges)
        self.edge_normal = at_edge[edge].reshape(-1, 3, 3)

    def _nearest_on(self, points: np.ndarray, which: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The signed distance from each point to triangle which[i], its
        absolute value, and the nearest point (Ericson, Real-Time
        Collision Detection, 5.1.5)."""
        a, b, c = (self.triangles[which, i] for i in range(3))
        ab, ac = b - a, c - a
        ap, bp, cp = points - a, points - b, points - c

        def dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            return np.einsum('ij,ij->i', u, v)

        d1, d2 = dot(ab, ap), dot(ac, ap)
        d3, d4 = dot(ab, bp), dot(ac, bp)
        d5, d6 = dot(ab, cp), dot(ac, cp)
        va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        with np.errstate(invalid='ignore', divide='ignore'):
            on_ab = d1 / (d1 - d3)
            on_ac = d2 / (d2 - d6)
            on_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            total = va + vb + vc
            v, w = vb / total, vc / total
        regions = [
            (d1 <= 0) & (d2 <= 0),                                # a
            (d3 >= 0) & (d4 <= d3),                               # b
            (vc <= 0) & (d1 >= 0) & (d3 <= 0),                    # ab
            (d6 >= 0) & (d5 <= d6),                               # c
            (vb <= 0) & (d2 >= 0) & (d6 <= 0),                    # ac
            (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),          # bc
        ]
        region = np.select(regions, range(6), 6)
        t = np.select([region == 2, region == 4, region == 5], [on_ab, on_ac,
                                                                on_bc], 0)
        nearest = np.select(
            [region[:, None] == k for k in range(6)],
            [a, b, a + t[:, None] * ab, c, a + t[:, None] * ac,
             b + t[:, None] * (c - b)],
            a + v[:, None] * ab + w[:, None] * ac)
        corner = self.corner_normal[which]
        edge = self.edge_normal[which]
        pseudo = np.select(
            [region[:, None] == k for k in range(6)],
            [corner[:, 0], corner[:, 1], edge[:, 0], corner[:, 2],
             edge[:, 1], edge[:, 2]], self.normal[which])
        offset = points - nearest
        distance = np.linalg.norm(offset, axis=1)
        return np.where(dot(offset, pseudo) < 0, -distance,
                        distance), distance, nearest

    def signed_distance(self, points: np.ndarray,
                        should_stop: Callable[[], bool] | None = None,
                        chunk: int = 1 << 16) -> np.ndarray | None:
        """The signed distance from each point (m, 3) to the mesh,
        positive outside. None if stopped."""
        result = self.nearest(points, should_stop, chunk)
        return None if result is None else result[0]

    def nearest(self, points: np.ndarray,
                should_stop: Callable[[], bool] | None = None,
                chunk: int = 1 << 16
                ) -> tuple[np.ndarray, np.ndarray] | None:
        """The signed distance from each point (m, 3) to the mesh,
        positive outside, and the nearest point on it. None if
        stopped."""
        signed = np.empty(len(points))
        nearest = np.empty((len(points), 3))
        for start in range(0, len(points), chunk):
            if should_stop is not None and should_stop():
                return None
            part = slice(start, start + chunk)
            signed[part], nearest[part] = self._chunk(points[part])
        return signed, nearest

    def _chunk(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        best = np.full(len(points), np.inf)
        signed = np.zeros(len(points))
        nearest = np.zeros((len(points), 3))
        todo = np.arange(len(points))
        k = 32
        while len(todo):
            k = min(k, len(self.samples))
            gap, near = self.tree.query(points[todo], k, workers=THREADS)
            gap, near = gap.reshape(len(todo), -1), near.reshape(len(todo), -1)
            # Each point's candidate triangles once, all in one go
            triangle = np.sort(self.parent[near], axis=1)
            new = np.ones(triangle.shape, dtype=bool)
            new[:, 1:] = triangle[:, 1:] != triangle[:, :-1]
            row, column = np.nonzero(new)
            s, d, q = self._nearest_on(points[todo[row]],
                                       triangle[row, column])
            # The nearest per point: rows in order, nearest first
            order = np.lexsort((d, row))
            first = order[np.r_[True, row[order][1:] != row[order][:-1]]]
            rows = todo[row[first]]
            better = d[first] < best[rows]
            rows, first = rows[better], first[better]
            best[rows], signed[rows], nearest[rows] = d[first], s[first], \
                q[first]
            # Every triangle nearer than the best found has a sample
            # within best + cover; if the k-th sample is nearer than
            # that, one may have been missed
            unsure = gap[:, -1] < best[todo] + self.cover
            if k == len(self.samples):
                break
            todo = todo[unsure]
            k *= 4
        return signed, nearest


def surface(volume: np.ndarray, threshold: float, spacing: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray]:
    """The isosurface's vertices in physical coordinates from voxel 0,
    and the area belonging to each (a third of each triangle's)."""
    from skimage.measure import marching_cubes

    vertices, faces, _, _ = marching_cubes(volume, threshold,
                                           spacing=tuple(spacing))
    tri = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0],
                                         tri[:, 2] - tri[:, 0]), axis=1)
    weight = np.bincount(faces.ravel(), np.repeat(area / 3, 3),
                         len(vertices))
    return vertices, weight


def band(inside: np.ndarray) -> np.ndarray:
    """The voxels with a face neighbor on the other side of the
    surface."""
    mark = np.zeros(inside.shape, dtype=bool)
    for k in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[k], hi[k] = slice(None, -1), slice(1, None)
        across = inside[tuple(lo)] != inside[tuple(hi)]
        mark[tuple(lo)] |= across
        mark[tuple(hi)] |= across
    return mark


def _principal(points: np.ndarray, weight: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    """Weighted centroid and principal axes (columns, largest first)."""
    center = np.average(points, axis=0, weights=weight)
    d = points - center
    _, axes = np.linalg.eigh((d * weight[:, None]).T @ d)
    axes = axes[:, ::-1]
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    return center, axes


def _kabsch(source: np.ndarray, target: np.ndarray, weight: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray]:
    """The rotation and translation that best map source onto target."""
    cs = np.average(source, axis=0, weights=weight)
    ct = np.average(target, axis=0, weights=weight)
    h = ((source - cs) * weight[:, None]).T @ (target - ct)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, 1, d]) @ u.T
    return rotation, ct - rotation @ cs


def place(mesh: Mesh, points: np.ndarray, weight: np.ndarray, how: str,
          iterations: int = 40, sample: int = 20000
          ) -> tuple[np.ndarray, np.ndarray, float]:
    """The rotation and translation taking the part's points into the
    model's coordinates (none, centers or best fit), and the RMS
    distance to the model's samples there."""
    rng = np.random.default_rng(0)
    pick = rng.choice(len(points), min(sample, len(points)), replace=False,
                      p=weight / weight.sum())
    p = points[pick]
    w = np.ones(len(p))

    def rms(rotation: np.ndarray, shift: np.ndarray) -> float:
        """To the nearest samples: enough to tell fits apart."""
        d, _ = mesh.tree.query(p @ rotation.T + shift, workers=THREADS)
        return float(np.sqrt(np.mean(d ** 2)))

    if how == 'none':
        return np.eye(3), np.zeros(3), rms(np.eye(3), np.zeros(3))
    model_center, model_axes = _principal(mesh.samples, mesh.sample_area)
    part_center, part_axes = _principal(points, weight)
    if how == 'centers':
        shift = model_center - part_center
        return np.eye(3), shift, rms(np.eye(3), shift)

    def refine(rotation: np.ndarray, shift: np.ndarray, exact: bool
               ) -> tuple[np.ndarray, np.ndarray]:
        """Iterative closest points: to the nearest samples, or to the
        exact nearest points of the model."""
        for _ in range(iterations):
            moved = p @ rotation.T + shift
            target = mesh.nearest(moved)[1] if exact else \
                mesh.samples[mesh.tree.query(moved, workers=THREADS)[1]]
            step_r, step_t = _kabsch(moved, target, w)
            rotation, shift = step_r @ rotation, step_r @ shift + step_t
            if np.abs(step_t).max() < 1e-4 * mesh.cover and \
                    np.abs(step_r - np.eye(3)).max() < 1e-6:
                break
        return rotation, shift

    # Each orientation the principal axes allow, fitted to the samples;
    # the best of them, to the model itself
    fits = []
    for signs in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
        rotation = (model_axes * signs) @ part_axes.T
        fit = refine(rotation, model_center - rotation @ part_center, False)
        fits.append((rms(*fit), fit))
    rotation, shift = refine(*min(fits, key=lambda f: f[0])[1], True)
    return rotation, shift, rms(rotation, shift)


def compare(volume: np.ndarray, triangles: np.ndarray,
            spacing: tuple[float, float, float], threshold: float | None,
            how: str, tolerance: float,
            should_stop: Callable[[], bool] | None = None
            ) -> dict[str, np.ndarray] | None:
    """The deviation array and table rows. None if stopped."""
    stop = should_stop or (lambda: False)
    spacing = np.asarray(spacing, dtype=float)
    if threshold is None:
        from skimage.filters import threshold_otsu
        stride = max(1, int(np.ceil((volume.size / 1e7) ** (1 / 3))))
        sample = volume[::stride, ::stride, ::stride]
        sample = sample[np.isfinite(sample)].astype(np.float64)
        # ISO-50: halfway between the mean gray values of the background
        # and the material, as Otsu's threshold splits them
        split = threshold_otsu(sample)
        threshold = 0.5 * float(sample[sample <= split].mean() +
                                sample[sample > split].mean())
    vertices, weight = surface(volume, threshold, spacing)
    if not len(vertices):
        raise RuntimeError(f'The volume has no surface at {threshold:g}')
    mesh = Mesh(triangles, float(spacing.min()))
    if stop():
        return None
    rotation, shift, _ = place(mesh, vertices, weight, how)
    if stop():
        return None
    deviation = mesh.signed_distance(vertices @ rotation.T + shift, stop)
    if deviation is None:
        return None
    near = band(volume >= threshold)
    voxels = np.argwhere(near) * spacing
    at_voxels = mesh.signed_distance(voxels @ rotation.T + shift, stop)
    if at_voxels is None:
        return None
    array = np.full(volume.shape, np.nan, dtype=np.float32)
    array[near] = at_voxels

    tolerance = tolerance if tolerance > 0 else float(spacing.min())
    mean = np.average(deviation, weights=weight)
    order = np.argsort(deviation)
    cumulative = np.cumsum(weight[order]) / weight.sum()

    def percentile(q: float) -> float:
        return float(deviation[order][np.searchsorted(cumulative, q)])

    summary = np.array([[
        len(deviation), mean,
        np.sqrt(np.average((deviation - mean) ** 2, weights=weight)),
        np.sqrt(np.average(deviation ** 2, weights=weight)),
        deviation.min(), deviation.max(),
        np.average(np.abs(deviation), weights=weight),
        percentile(0.05), percentile(0.5), percentile(0.95),
        100 * weight[np.abs(deviation) <= tolerance].sum() / weight.sum(),
        tolerance]])
    reach = max(abs(percentile(0.005)), abs(percentile(0.995)), tolerance)
    edges = np.linspace(-reach, reach, 42)
    counts, _ = np.histogram(np.clip(deviation, -reach, reach), edges,
                             weights=weight)
    histogram = np.column_stack([0.5 * (edges[:-1] + edges[1:]),
                                 100 * counts / weight.sum()])
    # The model's placement in the volume: x = R^T (m - t)
    to_volume = rotation.T
    placement = np.column_stack([np.arange(3), to_volume,
                                 -to_volume @ shift])
    return dict(array=array, summary=summary, histogram=histogram,
                placement=placement, threshold=threshold)


class CADDeviation(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, model_file: str = '',
                  model_scale: float = 1.0, alignment: str = 'best fit',
                  automatic_threshold: bool = True, threshold: float = 0.5,
                  tolerance: float = 0.0) -> dict | None:
        """The deviation of the part's surface from its CAD model."""
        volume = dataset.active_scalars
        if volume is None:
            raise RuntimeError('No scalars found!')
        if volume.ndim != 3:
            raise RuntimeError('The volume must be 3D')
        if not model_file:
            raise RuntimeError("Choose the CAD model's STL file")
        if alignment not in ('none', 'centers', 'best fit'):
            raise RuntimeError(f'Unknown alignment {alignment!r}')
        if not (np.isfinite(model_scale) and model_scale > 0):
            raise RuntimeError('The model scale must be greater than 0')
        triangles = read_stl(model_file) * model_scale
        spacing = tuple(float(s) for s in (dataset.spacing if
                        dataset.spacing is not None else (1.0, 1.0, 1.0)))
        self.progress.maximum = 2
        self.progress.value = 0
        self.progress.message = 'Comparing with the CAD model'
        rows = compare(volume, triangles, spacing,
                       None if automatic_threshold else threshold,
                       alignment, tolerance, lambda: self.canceled)
        if rows is None:
            return None
        dataset.set_scalars(ARRAY_NAME, rows['array'])
        self.progress.value = 2
        return {
            'deviation_summary': tomviz.utils.make_spreadsheet(
                SUMMARY_COLUMNS, rows['summary']),
            'deviation_histogram': tomviz.utils.make_spreadsheet(
                ['Deviation', 'Surface (%)'], rows['histogram'],
                axes_labels=('Deviation', 'Surface (%)')),
            'model_placement': tomviz.utils.make_spreadsheet(
                PLACEMENT_COLUMNS, rows['placement']),
        }
