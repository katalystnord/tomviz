"""Even out the brightness over the slices of a stack.

A detector sees the deep end of a cut face less well than the top, so the same
material gets darker downward. The light that a voxel gives is multiplied by a
field that is smooth over the image and the same for all slices. Its logarithm
is fitted with a polynomial to the most common material: what is much brighter
or darker, such as pores, counts for less and less as the fit goes on. A factor
for each slice, found together with it, takes out flicker between slices.
"""

import warnings
from typing import Sequence

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

# Images are averaged down to about this many pixels, and this many slices
PIXELS = 100
SLICES = 60
MOST_GAIN = 10.0


def powers(order: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(order + 1) for j in range(order + 1 - i)
            if i + j]


def terms(x: np.ndarray, y: np.ndarray, order: int) -> np.ndarray:
    return np.stack([x ** i * y ** j for i, j in powers(order)], -1)


def places(first: int, last: int, length: int, by: int) -> np.ndarray:
    """The middles of the averaged pixels, from -1 to 1 over the image."""
    n = (last - first) // by
    return 2 * (first + by * (np.arange(n) + 0.5) - 0.5) / max(
        length - 1, 1) - 1


def binned(scan: np.ndarray, area: tuple[slice, slice], by: int,
           slices: np.ndarray) -> np.ndarray:
    out = []
    for z in slices:
        a = scan[(*area, z)].astype(np.float32)
        x, y = (n // by for n in a.shape)
        out.append(a[:x * by, :y * by].reshape(x, by, y, by).mean((1, 3)))
    return np.stack(out, -1)


def fit(light: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray,
                                                       np.ndarray]:
    """The field (weights of basis [x, y, k]) and a level for each slice of
    the logarithm of light [x, y, z], by the most common material, and which
    voxels are of it."""
    values = np.log(np.maximum(light, 1e-6))
    # So dark that there is nothing
    some = light > 0.02 * np.percentile(light, 90)
    field = np.zeros(basis.shape[-1])
    # The peak of the histogram, not the middle, is the common material
    counts, edges = np.histogram(values[some], 100)
    level = np.full(light.shape[2], edges[counts.argmax()] / 2 +
                    edges[counts.argmax() + 1] / 2)
    flat = basis.reshape(-1, basis.shape[-1])
    width = max(float(np.subtract(*np.percentile(values[some], (75, 25)))),
                0.02)
    for step in range(40):
        rest = values - level
        off = rest - (basis @ field)[..., None]
        weight = some * np.exp(-0.5 * (off / width) ** 2)
        total = weight.sum(2).reshape(-1)
        side = flat * total[:, None]
        square = flat.T @ side + 1e-6 * total.sum() * np.eye(flat.shape[1])
        field = np.linalg.solve(square, flat.T @ (weight * rest).sum(
            2).reshape(-1))
        off = values - (basis @ field)[..., None]
        level = (weight * off).sum((0, 1)) / np.maximum(
            weight.sum((0, 1)), 1e-12)
        spread = np.sqrt((weight * (off - level) ** 2).sum() /
                         max(weight.sum(), 1e-12))
        # Closer in with each step, to leave out the other materials
        width = max(0.02, 0.85 * width, float(spread))
    return field, level, some & (np.abs(off - level) < 0.15)


class EvenOutShading(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, detail: str = 'curve',
                  match_slices: bool = True,
                  area_x: Sequence[int] = (0, 0),
                  area_y: Sequence[int] = (0, 0),
                  dark_level: float = 0.0) -> dict | None:
        """Even Out Shading: see the description in EvenOutShading.json."""
        order = {'slope': 1, 'curve': 2, 'more': 3}[detail]
        scan = dataset.active_scalars
        if scan.ndim != 3:
            raise ValueError('Expected a stack of slices')
        area = []
        for (first, last), length, name in zip((area_x, area_y), scan.shape,
                                               'XY'):
            last = min(last, length - 1) if last > 0 else length - 1
            if not 0 <= first < last:
                raise ValueError(f'{name} {first} to {last} do not fit a '
                                 f'scan of {length} pixels')
            area.append(slice(int(first), int(last) + 1))
        count = scan.shape[2]
        self.progress.maximum = 2 * count
        by = max(1, max(s.stop - s.start for s in area) // PIXELS)
        slices = np.arange(count) if match_slices else np.unique(
            np.linspace(0, count - 1, SLICES).astype(int))
        light = binned(scan, tuple(area), by, slices) - dark_level
        if light.max() <= 0:
            raise ValueError('Nothing is brighter than the Dark Level')
        self.progress.value = count
        x, y = (places(s.start, s.stop, n, by)
                for s, n in zip(area, scan.shape))
        basis = terms(x[:, None], y[None], order)
        middle = basis.mean((0, 1))
        field, level, common = fit(light, basis - middle)
        share = float(common.mean())
        if share < 0.3:
            warnings.warn(f'Only {100 * share:.0f}% of the image is of one '
                          'brightness, so the shading is not sure. Try an '
                          'area with much of one material.')

        # Outside of the area the field stays as at its border
        x, y = (np.clip(np.linspace(-1, 1, n), p[0], p[-1])
                for n, p in zip(scan.shape, (x, y)))
        shade = np.exp((terms(x[:, None], y[None], order) - middle) @ field)
        shade = np.maximum(shade / np.median(shade), 1 / MOST_GAIN)
        factor = np.exp(level - np.median(level)) if match_slices else (
            np.ones(count))
        out = np.empty_like(scan, order='F')
        whole = np.issubdtype(scan.dtype, np.integer)
        limits = np.iinfo(scan.dtype) if whole else None
        for z in range(count):
            if self.canceled:
                return None
            new = (scan[:, :, z] - dark_level) / (shade * factor[z]
                                                  ) + dark_level
            if whole:
                new = np.clip(np.rint(new), limits.min, limits.max)
            out[:, :, z] = new
            self.progress.value = count + z + 1
        dataset.active_scalars = out

        rows = np.linspace(0, scan.shape[1] - 1, 200).astype(int)
        profile = np.column_stack([rows, 100 * shade.mean(0)[rows]])
        low, high = np.percentile(shade[tuple(area)], (1, 99))
        print(f'The same material was {100 * (high / low - 1):.0f}% brighter '
              'at the brightest place than at the darkest.')
        if match_slices:
            print(f'Slices differed by up to '
                  f'{100 * (factor.max() / factor.min() - 1):.0f}% in '
                  'brightness.')
        return {'shading': tomviz.utils.make_spreadsheet(
            ['Y (Pixels)', 'Brightness (%)'], profile,
            axes_labels=('Y (Pixels)', 'Brightness (%)'))}
