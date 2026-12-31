"""How much of the surface of one material another one covers.

For a binder on particles, a coating, a catalyst on its support, or anything
else that sits on something. The surface is where voxels of the material have
a neighbor that is not of it. Counting the faces of voxels makes a slanted
surface too large, by up to the square root of 3. So each face counts by how
much it faces the way the smooth surface does: summed over a flat surface at
any tilt that is its true area.

Borders of the scan are cuts and no surfaces.
"""

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

SUMMARY = ['Surface Area', 'Covered (%)', 'Near (%)', 'Bare (%)', 'Objects',
           'Objects Touched (%)', 'Volume of Covering Material',
           'Share of It That Touches (%)']
OBJECTS = ['Object', 'Volume', 'Surface Area', 'Covered (%)', 'Near (%)']
# Distances in the table of what is around the surface
STEPS = 30
# How many voxels deep the map of the surface is, to be seen well in 3D
DEEP = 3
LOOKS = [('Not Surface', (0.0, 0.0, 0.0, 0.0)),
         ('Bare', (0.6, 0.65, 0.7, 1.0)),
         ('Near', (1.0, 0.8, 0.2, 1.0)),
         ('Covered', (0.85, 0.15, 0.15, 1.0))]


def directions(inside: np.ndarray, spacing: np.ndarray, axis: int
               ) -> np.ndarray:
    """How much the surface near each voxel faces along axis, 0 to 1, from
    the slope of the smoothed material."""
    from scipy.ndimage import gaussian_filter
    smooth = gaussian_filter(inside.astype(np.float32), 1.5, truncate=3)
    total = np.zeros(inside.shape, np.float32)
    mine = total
    for k in range(3):
        square = np.gradient(smooth, spacing[k], axis=k) ** 2 if (
            inside.shape[k] > 1) else np.zeros_like(total)
        total = total + square
        if k == axis:
            mine = square
    return np.sqrt(mine / np.maximum(total, 1e-20))


def faces(inside: np.ndarray, spacing: np.ndarray) -> tuple[
        np.ndarray, np.ndarray, np.ndarray]:
    """For each face of the surface the flat numbers of the voxels inside and
    outside of it, and its share of the area."""
    inner, outer, areas = [], [], []
    number = np.arange(inside.size).reshape(inside.shape)
    for k in range(3):
        if inside.shape[k] < 2:
            continue
        low = tuple(slice(None, -1) if i == k else slice(None)
                    for i in range(3))
        high = tuple(slice(1, None) if i == k else slice(None)
                     for i in range(3))
        along = directions(inside, spacing, k)
        area = float(np.prod(np.delete(spacing, k)))
        for a, b in ((low, high), (high, low)):
            edge = inside[a] & ~inside[b]
            inner.append(number[a][edge])
            outer.append(number[b][edge])
            areas.append(area * (along[a][edge] + along[b][edge]) / 2)
    return tuple(np.concatenate(i) for i in (inner, outer, areas))


def deepen(kinds: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """The kinds of the surface voxels also for those just below them. Where
    different ones meet, the most covered one."""
    from scipy.ndimage import maximum_filter
    for _ in range(DEEP - 1):
        kinds = np.where((kinds == 0) & inside, maximum_filter(kinds, 3),
                         kinds)
    return kinds


def around(distance: np.ndarray, cover: np.ndarray, farthest: float,
           step: float) -> np.ndarray:
    """The share of the voxels at each distance from the surface, up to
    farthest, that is of the covering material, in %."""
    bins = max(1, min(STEPS, int(farthest / step)))
    edges = np.linspace(0, farthest, bins + 1)
    outside = distance > 0
    which = np.digitize(distance[outside], edges, right=True) - 1
    every = np.bincount(which, minlength=bins + 1)[:bins]
    some = np.bincount(which, cover[outside], bins + 1)[:bins]
    share = 100 * some / np.maximum(every, 1)
    share[every == 0] = np.nan
    mean = 100 * cover[outside].mean() if outside.any() else np.nan
    return np.column_stack([(edges[1:] + edges[:-1]) / 2, share,
                            np.full(bins, mean)])


class SurfaceCoverage(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, material: int = 1, cover: int = 2,
                  gap: float = 0.0, near: float = 0.0,
                  farthest: float = 0.0) -> dict | None:
        """Surface Coverage: see the description in SurfaceCoverage.json."""
        from scipy.ndimage import distance_transform_edt, label
        labels = dataset.active_scalars
        if labels.ndim != 3:
            raise ValueError('Expected a volume with one value per voxel')
        if material == cover:
            raise ValueError('The two materials must have different labels')
        spacing = np.array(dataset.spacing or (1.0, 1.0, 1.0), float)
        inside, covering = labels == material, labels == cover
        for part, value in ((inside, material), (covering, cover)):
            if not part.any():
                known = np.unique(labels.ravel(order='K')[
                    ::max(1, labels.size // 1_000_000)])[:10]
                raise ValueError(
                    f'No voxel has the label {value}. There are: '
                    f'{", ".join(f"{i:g}" for i in known)}')
        near = max(near, gap) if near > 0 else gap + 3 * float(spacing.max())
        farthest = farthest if farthest > 0 else 20 * float(spacing.max())
        self.progress.maximum = 5
        inner, outer, area = faces(inside, spacing)
        if self.canceled:
            return None
        if not len(area):
            raise ValueError(f'Label {material} fills the scan and has no '
                             'surface')
        self.progress.value = 1
        away = distance_transform_edt(~covering, spacing).astype(np.float32)
        at = away.ravel()[outer]
        if self.canceled:
            return None
        self.progress.value = 2
        # A little more, for distances that are rounded
        touches = at <= gap * (1 + 1e-5)
        close = at <= near * (1 + 1e-5)
        kinds = np.zeros(labels.size, np.uint8)
        kinds[inner] = 1
        kinds[inner[close]] = 2
        kinds[inner[touches]] = 3
        kinds = deepen(kinds.reshape(labels.shape), inside)
        # The material that touches: all of what hangs together with it
        parts, _ = label(covering, np.ones((3, 3, 3)))
        beside = np.unique(parts.ravel()[outer[at == 0]])
        attached = np.isin(parts, beside[beside > 0]).sum()
        self.progress.value = 3

        objects, count = label(inside, np.ones((3, 3, 3)))
        which = objects.ravel()[inner]

        def total(weight: np.ndarray) -> np.ndarray:
            return np.bincount(which, weight, count + 1)[1:]

        own = total(area)
        voxel = float(spacing.prod())
        volume = voxel * np.bincount(objects.ravel(),
                                     minlength=count + 1)[1:]
        covered = total(area * touches)
        nearly = total(area * (close & ~touches))
        with np.errstate(invalid='ignore', divide='ignore'):
            each = np.column_stack([np.arange(1, count + 1), volume, own,
                                    100 * covered / own, 100 * nearly / own])
        if self.canceled:
            return None
        self.progress.value = 4

        whole = float(area.sum())
        shares = [100 * float(i.sum()) / whole for i in (covered, nearly)]
        summary = np.array([[
            whole, *shares, 100 - sum(shares), count,
            100 * float((covered > 0).mean()), voxel * float(covering.sum()),
            100 * float(attached / covering.sum())]])
        print(f'{shares[0]:.1f}% of the surface of label {material} is '
              f'covered by label {cover}, {shares[1]:.1f}% is within '
              f'{near:.4g} of it, and {summary[0, 3]:.1f}% is bare.')
        if count > 1:
            print(f'Of its {count} objects, {summary[0, 5]:.0f}% are '
                  'touched.')
        profile = around(distance_transform_edt(~inside, spacing), covering,
                         farthest, float(spacing.min()))
        child = dataset.create_child_dataset()
        child.set_scalars('Surface Coverage', np.asfortranarray(
            kinds))
        child.active_name = 'Surface Coverage'
        child.metadata = dict(child.metadata, labels=LOOKS)
        self.progress.value = 5
        columns = ['Distance', f'Label {cover} (%)', 'Average (%)']
        return {
            'where': child,
            'coverage': tomviz.utils.make_spreadsheet(SUMMARY, summary),
            'around': tomviz.utils.make_spreadsheet(
                columns, profile, axes_labels=(
                    'Distance from the Surface', f'Label {cover} (%)')),
            'objects': tomviz.utils.make_spreadsheet(OBJECTS, each),
        }
