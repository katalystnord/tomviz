"""How much of the surface of one material another one covers.

For a binder on particles, a coating, a catalyst on its support, or anything
else that sits on something. The surface is where voxels of the material have
a neighbor that is not of it. Counting the faces of voxels makes a slanted
surface too large, by up to the square root of 3. So each face counts by how
much it faces the way the smooth surface does: summed over a flat surface at
any tilt that is its true area.

Borders of the scan are cuts and no surfaces.

An edge in a scan is a slope through all the grays between its two sides. So
of three materials in one image, the one of the middle gray also seems to be a
thin coat on every edge between the other two. A binder between air and
particles in gray would cover all particles; a brighter binder would seem to
have a skin of particle. Such a coat has the same thickness everywhere, that
of the edge, which is measured here, and everything as thin is left out.
"""

import warnings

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
# Edges of a scan are not thicker than this, in voxels
THICKEST = 5
# How many voxels deep the map of the surface is, to be seen well in 3D
DEEP = 3
LOOKS = [('Not Surface', (0.0, 0.0, 0.0, 0.0)),
         ('Bare', (0.6, 0.65, 0.7, 1.0)),
         ('Near', (1.0, 0.8, 0.2, 1.0)),
         ('Covered', (0.85, 0.15, 0.15, 1.0)),
         ('Inside', (0.35, 0.37, 0.4, 1.0))]


def thickness_of_edges(middle: np.ndarray, bright: np.ndarray,
                       spacing: np.ndarray) -> float:
    """How thick the coat of the middle material is that comes from the edges
    of the other one, 0 if there is none, as in a label map."""
    from scipy.ndimage import binary_dilation, distance_transform_edt
    air = ~(middle | bright)
    skin = binary_dilation(bright) & ~bright
    if not air.any() or not skin.any() or (skin & air).sum() > (
            0.05 * skin.sum()):
        return 0.0
    # Where nothing real is on it, the air is as near as the coat is thick
    away = distance_transform_edt(~air, spacing)[skin]
    thin = float(np.percentile(away, 10))
    return thin if thin <= THICKEST * spacing.max() else 0.0


def without_thin(part: np.ndarray, thinnest: float, spacing: np.ndarray
                 ) -> np.ndarray:
    """part without its layers thinner than thinnest."""
    from scipy.ndimage import distance_transform_edt
    # From the middle of a voxel to the face of the next is half of one
    core = distance_transform_edt(part, spacing) > thinnest / 2 + (
        spacing.min() / 2)
    if not core.any():
        return core
    return part & (distance_transform_edt(~core, spacing) <= thinnest / 2 + (
        spacing.min() / 2))


def in_range(image: np.ndarray, limits: tuple[float, float], what: str
             ) -> np.ndarray:
    """The voxels of image from the first to the last of limits."""
    if image.ndim != 3:
        raise ValueError('Expected a volume with one value per voxel')
    low, high = limits
    part = (image >= low) & (image <= high)
    if not part.any():
        raise ValueError(
            f'No voxel of the {what} is from {low:g} to {high:g}. The image '
            f'has {image.min():g} to {image.max():g}.')
    return part


def without_edges(image: np.ndarray, inside: np.ndarray, covering: np.ndarray,
                  thinnest: float, spacing: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, float]:
    """The two materials without the coat that edges look like, and how thin
    a layer was left out, 0 for none."""
    rest = ~(inside | covering)
    if not rest.any():
        return inside, covering, 0.0
    # A million voxels are enough for the grays
    step = max(1, image.size // 1_000_000)
    grays = [np.median(image[part][::step])
             for part in (rest, inside, covering)]
    order = np.argsort(grays)
    if order[1] == 0:
        return inside, covering, 0.0
    first = order[1] == 1
    middle, other = (inside, covering) if first else (covering, inside)
    edge = thickness_of_edges(middle, other, spacing)
    if thinnest <= 0:
        if not edge:
            return inside, covering, 0.0
        thinnest = 1.25 * edge + float(spacing.min())
    middle = without_thin(middle, thinnest, spacing)
    what = 'material' if first else 'cover'
    if not middle.any():
        raise ValueError(f'All of the {what} is thinner than {thinnest:.3g}, '
                         'and could be the edges of the other one')
    if edge:
        warnings.warn(
            f'The gray of the {what} is between the two others, so every edge '
            f'seems to have a thin coat of it. Layers thinner than '
            f'{thinnest:.3g} were left out, real ones too.')
    return ((middle, other) if first else (other, middle)) + (thinnest,)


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
    different ones meet, the most covered one. The rest of the inside is 4, so
    that objects cut by the border of the scan do not look hollow."""
    from scipy.ndimage import maximum_filter
    for _ in range(DEEP - 1):
        kinds = np.where((kinds == 0) & inside, maximum_filter(kinds, 3),
                         kinds)
    kinds[(kinds == 0) & inside] = 4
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

    def transform(self, dataset: Dataset, material_image: str = '',
                  material_range: tuple[float, float] = (1, 1),
                  cover_image: str = '',
                  cover_range: tuple[float, float] = (2, 2),
                  thinnest: float = 0.0, gap: float = 0.0, near: float = 0.0,
                  farthest: float = 0.0) -> dict | None:
        """Surface Coverage: see the description in SurfaceCoverage.json."""
        from scipy.ndimage import distance_transform_edt, label
        spacing = np.array(dataset.spacing or (1.0, 1.0, 1.0), float)
        images = [name or dataset.active_name
                  for name in (material_image, cover_image)]
        inside, covering = (
            in_range(dataset.scalars(name), limits, what)
            for name, limits, what in zip(images, (
                material_range, cover_range), ('material', 'cover')))
        shape = inside.shape
        reach = gap
        if images[0] == images[1]:
            # They may meet at a gray, as 75 to 165 and 165 to 255 do
            inside &= ~covering
            if (max(material_range[0], cover_range[0])
                    < min(material_range[1], cover_range[1])
                    or not inside.any()):
                raise ValueError('The two ranges must not overlap')
            inside, covering, thinnest = without_edges(
                dataset.scalars(images[0]), inside, covering, thinnest,
                spacing)
            if thinnest:
                # What is left ends up to a voxel from the surface
                reach = max(gap, float(spacing.max()))
        near = max(near, reach) if near > 0 else reach + 3 * float(
            spacing.max())
        farthest = farthest if farthest > 0 else 20 * float(spacing.max())
        self.progress.maximum = 5
        inner, outer, area = faces(inside, spacing)
        if self.canceled:
            return None
        if not len(area):
            raise ValueError('The material fills the scan and has no surface')
        self.progress.value = 1
        away = distance_transform_edt(~covering, spacing).astype(np.float32)
        # In two images both can be in one voxel
        at = np.where(covering.ravel()[inner], 0, away.ravel()[outer])
        if self.canceled:
            return None
        self.progress.value = 2
        # A little more, for distances that are rounded
        touches = at <= reach * (1 + 1e-5)
        close = at <= near * (1 + 1e-5)
        kinds = np.zeros(inside.size, np.uint8)
        kinds[inner] = 1
        kinds[inner[close]] = 2
        kinds[inner[touches]] = 3
        kinds = deepen(kinds.reshape(shape), inside)
        # The material that touches: all of what hangs together with it
        parts, _ = label(covering, np.ones((3, 3, 3)))
        beside = np.unique(np.concatenate([parts.ravel()[i[touches]]
                                         for i in (inner, outer)]))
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
        print(f'{shares[0]:.1f}% of the surface is covered, {shares[1]:.1f}% '
              f'is within {near:.4g} of what covers it, and '
              f'{summary[0, 3]:.1f}% is bare.')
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
        columns = ['Distance', 'Covering Material (%)', 'Average (%)']
        return {
            'where': child,
            'coverage': tomviz.utils.make_spreadsheet(SUMMARY, summary),
            'around': tomviz.utils.make_spreadsheet(
                columns, profile, axes_labels=(
                    'Distance from the Surface', columns[1])),
            'objects': tomviz.utils.make_spreadsheet(OBJECTS, each),
        }
