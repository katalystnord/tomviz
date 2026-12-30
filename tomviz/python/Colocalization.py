"""Where two colors of a microscope scan meet, and whether by chance.

Pearson's correlation is over all voxels. Over only those where a color is
present it would be below zero for unrelated colors. Manders' coefficients are
the share of the light of each color that is where the other one is too, both
above their thresholds.

Any two dense colors overlap somewhere. What chance gives is measured on the
scan itself: one color is moved sideways against the other, over all possible
distances, wrapped around at the borders (van Steensel et al. 1996). That
keeps the structure of each color and its change with depth, and only breaks
the link between them.
"""

import warnings
from typing import Callable

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

NAMES = ('Pearson', 'Manders M1', 'Manders M2')
# How solid the places with one color only are drawn
FAINT = 0.05
COLUMNS = ['Threshold 1', 'Threshold 2', *NAMES,
           'Volume 1 (%)', 'Volume 2 (%)', 'Both (%)',
           'Pearson by Chance', 'M1 by Chance', 'M2 by Chance',
           'Chance Reaches Pearson (%)', 'Chance Reaches M1 (%)',
           'Chance Reaches M2 (%)']


def otsu(a: np.ndarray) -> float:
    from skimage.filters import threshold_otsu
    step = max(1, a.size // 5_000_000)
    return float(threshold_otsu(a.ravel(order='K')[::step]))


def costes(a: np.ndarray, b: np.ndarray) -> tuple[float, float] | None:
    """The thresholds of Costes et al. 2004: down the line through both
    colors, to where the voxels below no longer rise and fall together. None
    if the colors do not rise together, or do so down to the darkest voxels,
    as in scans with little noise in the dark."""
    step = max(1, a.size // 2_000_000)
    x = a.ravel(order='F')[::step].astype(np.float64)
    y = b.ravel(order='F')[::step].astype(np.float64)
    (xx, xy), (_, yy) = np.cov(x, y)
    if xy <= 0:
        return None
    slope = (yy - xx + np.sqrt((yy - xx) ** 2 + 4 * xy * xy)) / (2 * xy)
    offset = y.mean() - slope * x.mean()
    low, high = float(x.min()), float(x.max())
    for _ in range(24):
        at = (low + high) / 2
        below = (x < at) | (y < slope * at + offset)
        p, q = x[below], y[below]
        apart = p.size < 3 or p.std() == 0 or q.std() == 0 or (
            np.corrcoef(p, q)[0, 1] <= 0)
        low, high = (at, high) if apart else (low, at)
    other = slope * high + offset
    return (high, other) if high > x.min() and other > y.min() else None


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def measure(a: np.ndarray, b: np.ndarray, in_a: np.ndarray,
            in_b: np.ndarray) -> list[float]:
    """The numbers of NAMES. in_a and in_b mark where the colors are."""
    both = in_a & in_b

    def share(light: np.ndarray, where: np.ndarray) -> float:
        whole = light[where].sum(dtype=np.float64)
        return float(light[both].sum(dtype=np.float64) / whole
                     ) if whole > 0 else float('nan')

    return [_pearson(a.ravel(), b.ravel()),
            share(a, in_a), share(b, in_b)]


def moved(a: np.ndarray, b: np.ndarray, in_a: np.ndarray, in_b: np.ndarray,
          should_stop: Callable[[], bool] = lambda: False,
          progress: Callable[[float], None] = lambda part: None
          ) -> np.ndarray | None:
    """Pearson, M1 and M2 with b moved by every distance along x and y,
    [3, x, y], from one Fourier transform of each slice. None if stopped."""
    from scipy import fft

    shape, nz = a.shape[:2], a.shape[2]
    means = [float(c.mean(dtype=np.float64)) for c in (a, b)]
    sums = np.zeros((3, shape[0], shape[1] // 2 + 1), np.complex128)

    def forward(slab: np.ndarray) -> np.ndarray:
        return fft.rfft2(slab.astype(np.float64), workers=-1)

    for z in range(nz):
        if should_stop():
            return None
        x, y, p, q = a[:, :, z], b[:, :, z], in_a[:, :, z], in_b[:, :, z]
        here, there = forward(p), forward(q)
        sums[0] += np.conj(forward(y - means[1])) * forward(x - means[0])
        sums[1] += np.conj(there) * forward(x * p)
        sums[2] += np.conj(forward(y * q)) * here
        progress((z + 1) / nz)
    out = fft.irfft2(sums, shape, workers=-1)
    scale = (a.std(dtype=np.float64) * b.std(dtype=np.float64) * a.size,
             a[in_a].sum(dtype=np.float64), b[in_b].sum(dtype=np.float64))
    return out / np.maximum(np.array(scale), 1e-30)[:, None, None]


def chance(maps: np.ndarray, spacing: tuple[float, ...], least: float
           ) -> tuple[list[float], list[float]]:
    """For Pearson, M1 and M2, the mean over the moves of at least the
    distance least, and the share of these that reach the unmoved value."""
    away = [np.minimum(np.arange(n), n - np.arange(n)) * s
            for n, s in zip(maps.shape[1:], spacing)]
    far = np.hypot(away[0][:, None], away[1][None]) >= least
    if not far.any():
        raise ValueError(f'The scan is too small to move a color by {least}')
    values = maps[:, far]
    return (list(values.mean(axis=1)),
            list(100 * (values >= maps[:, :1, 0] - 1e-9).mean(axis=1)))


def label_looks(names: list[str], colors: dict[str, tuple[float, ...]]
                ) -> list[tuple[str, tuple[float, ...]]]:
    """A name and a color (red, green, blue, opacity) for each label: each
    color of the scan is faint and as in the scan, and both are solid white."""
    own = [colors.get(name, other) for name, other in
           zip(names, ((0.0, 1.0, 0.0), (1.0, 0.0, 1.0)))]
    return [('Neither', (0.0, 0.0, 0.0, 0.0)),
            *((f'Only {name}', (*color, FAINT))
              for name, color in zip(names, own)),
            ('Both', (1.0, 1.0, 1.0, 1.0))]


class Colocalization(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset,
                  selected_scalars: tuple[str, ...] | None = None,
                  method: str = 'otsu', threshold_1: float = 0.0,
                  threshold_2: float = 0.0,
                  distance: float = 2.0) -> dict | None:
        """Colocalization: see the description in Colocalization.json."""
        names = list(selected_scalars or dataset.scalars_names)
        if len(names) != 2:
            raise ValueError('Select two colors; now there are '
                             f'{len(names)}: {", ".join(names)}')
        a, b = (dataset.scalars(name) for name in names)
        if a.ndim != 3:
            raise ValueError('Expected a volume with one value per voxel')
        spacing = dataset.spacing or (1.0, 1.0, 1.0)
        self.progress.maximum = 100
        limits = (threshold_1, threshold_2)
        if method == 'costes':
            limits = costes(a, b)
            if limits is None:
                warnings.warn('There are no Costes thresholds for these '
                              'colors. Otsu thresholds are used instead.')
        if method == 'otsu' or limits is None:
            limits = otsu(a), otsu(b)
        in_a, in_b = a > limits[0], b > limits[1]
        for name, inside in zip(names, (in_a, in_b)):
            if not inside.any():
                raise ValueError(f'Nothing of {name} is above its threshold')
        self.progress.value = 10
        numbers = measure(a, b, in_a, in_b)

        def progress(part: float) -> None:
            self.progress.value = int(10 + 85 * part)

        maps = moved(a, b, in_a, in_b, lambda: self.canceled, progress)
        if maps is None:
            return None
        mean, reached = chance(maps, spacing, distance)
        kinds = in_a.astype(np.uint8)
        kinds[in_b] += 2
        shares = [100 * float(c.mean()) for c in (in_a, in_b, in_a & in_b)]
        table = np.array([[*limits, *numbers, *shares, *mean, *reached]])
        for i, name in enumerate(names):
            print(f'{100 * numbers[1 + i]:.0f}% of the light of {name} is '
                  f'where {names[1 - i]} is; by chance it would be '
                  f'{100 * mean[1 + i]:.0f}%.')

        print(f"Pearson is {numbers[0]:.2f}; by chance it would be "
              f"{mean[0]:.2f}.")
        print(f'Faint is only {names[0]} (1) or {names[1]} (2), and solid '
              'white is both (3).')

        n = a.shape[0]
        steps = np.arange(-(n // 2), n - n // 2)
        profile = np.column_stack([steps * spacing[0], maps[0][steps, 0]])
        child = dataset.create_child_dataset()
        child.set_scalars('Colocalization', np.asfortranarray(kinds))
        child.active_name = 'Colocalization'
        child.metadata = dict(child.metadata, labels=label_looks(
            names, dataset.metadata.get('colors', {})))
        self.progress.value = 100
        return {
            'where': child,
            'colocalization': tomviz.utils.make_spreadsheet(COLUMNS, table),
            'moved': tomviz.utils.make_spreadsheet(
                ['Moved Along X', 'Pearson'], profile,
                axes_labels=('Moved along X', 'Pearson')),
        }
