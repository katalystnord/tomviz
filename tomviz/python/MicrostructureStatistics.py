"""Statistical microstructure descriptors of one phase: the two-point
correlation function, chord length distributions and the lineal path
function.

- Two-point correlation S2(r): the probability that two points a
  distance r apart both lie in the phase. S2(0) is the volume fraction,
  and S2 falls to its square for distances beyond the structure's
  correlation length. Radially averaged, and along each axis.
- Chord lengths: the lengths of the runs of phase voxels along each
  axis. Chords cut by the edge of the volume or of the sample are left
  out, since their length is unknown, and the others are weighted by
  how many places they could fit (Miles-Lantuejoul), since the edges
  cut long chords more often than short ones.
- Lineal path L(r): the probability that a segment of length r along an
  axis lies entirely in the phase. L(0) is the volume fraction.

NaN voxels are outside the sample and count for nothing. Distances are
in the units of the voxel spacing; along each axis they reach at most
half of the volume's length.
"""

from typing import Callable

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

AXES = ('X', 'Y', 'Z')
SUMMARY_COLUMNS = ['Volume Fraction', 'Mean Chord X', 'Mean Chord Y',
                   'Mean Chord Z', 'Chords X', 'Chords Y', 'Chords Z']
CHORD_COLUMNS = (['Voxels'] + [f'Length {a}' for a in AXES] +
                 [f'Chords along {a} (%)' for a in AXES])


def lags_for(distance: float, shape: tuple[int, ...],
             spacing: tuple[float, float, float]) -> list[int]:
    """The lag in voxels along each axis that reaches distance, at most
    half of the axis (and at least 0)."""
    return [max(0, min(int(np.ceil(distance / s - 1e-9)), (n - 1) // 2))
            for n, s in zip(shape, spacing)]


def two_point(phase: np.ndarray, sample: np.ndarray, lags: list[int]
              ) -> tuple[np.ndarray, np.ndarray]:
    """S2 for every lag (dx, dy, dz) with |dk| <= lags[k]: an array of
    shape (2 lags[k] + 1 for each k), lag 0 at the center, and the
    number of pairs of sample voxels at each lag. Each value is the share
    of those pairs that are both in the phase; NaN where there are
    none."""
    from scipy import fft
    shape = [fft.next_fast_len(n + m) for n, m in zip(phase.shape, lags)]
    idx = np.ix_(*[np.r_[n - m:n, 0:m + 1] for n, m in zip(shape, lags)])

    def correlate(a: np.ndarray) -> np.ndarray:
        f = fft.rfftn(a.astype(np.float32), shape, workers=-1)
        f *= f.conj()
        # Lags -m..m along each axis, wrapped
        return fft.irfftn(f, shape, workers=-1)[idx]

    pairs = np.rint(correlate(sample))
    both = correlate(phase & sample)
    with np.errstate(invalid='ignore', divide='ignore'):
        s2 = both / pairs
    s2[pairs < 1] = np.nan
    return s2, pairs


def radial_average(s2: np.ndarray, pairs: np.ndarray,
                   spacing: tuple[float, float, float], step: float
                   ) -> tuple[np.ndarray, np.ndarray]:
    """The mean of s2 over shells of width step around lag 0, each lag
    weighted by its pairs, at distances 0, step, 2 step, ... as far as
    any axis reaches; NaN beyond the shells every axis reaches. With
    step the smallest spacing, lag 0 is alone in the first shell."""
    m = [n // 2 for n in s2.shape]
    axes = np.ogrid[tuple(slice(0, n) for n in s2.shape)]
    r2 = sum((((a - c) * np.float32(s)) ** 2).astype(np.float32)
             for a, c, s in zip(axes, m, spacing))
    shell = np.rint(np.sqrt(r2) / step).astype(np.int32)
    reach = [c * s for c, s in zip(m, spacing)]
    whole = int(np.floor(min(reach) / step + 1e-9)) + 1
    n_rows = int(np.floor(max(reach) / step + 1e-9)) + 1
    keep = (shell < whole) & (pairs > 0)
    sums = np.bincount(shell[keep], (s2 * pairs)[keep], n_rows)
    weights = np.bincount(shell[keep], pairs[keep], n_rows)
    # Shells past whole have no lags kept: 0 / 0, NaN
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.arange(n_rows) * step, sums / weights


def runs(mask: np.ndarray, axis: int
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """The runs of True along an axis: their start and end (exclusive)
    indices, the line each is on, and the line length."""
    lines = np.moveaxis(mask, axis, -1).reshape(-1, mask.shape[axis])
    n = lines.shape[1]
    padded = np.zeros((lines.shape[0], n + 2), dtype=np.int8)
    padded[:, 1:-1] = lines
    edges = np.diff(padded, axis=1)
    line, start = np.nonzero(edges == 1)
    _, end = np.nonzero(edges == -1)
    # Both in row-major order, so the k-th start pairs with the k-th end
    return start, end, line, n


def chords(phase: np.ndarray, sample: np.ndarray, axis: int
           ) -> tuple[np.ndarray, np.ndarray]:
    """Lengths in voxels of the chords of the phase along an axis that
    end inside the sample on both sides, and the weight of each: one
    over the number of places a chord of that length fits in the run of
    sample voxels it lies in, with a sample voxel outside the phase
    before and after it."""
    start, end, line, n = runs(phase & sample, axis)
    inside = np.moveaxis(sample, axis, -1).reshape(-1, n)
    before = start > 0
    before[before] = inside[line[before], start[before] - 1]
    after = end < n
    after[after] = inside[line[after], end[after]]
    keep = before & after
    start, end, line = start[keep], end[keep], line[keep]
    # The sample run each chord lies in: the last one starting at or
    # before it, on a line numbered as positions along all lines
    s_start, s_end, s_line, _ = runs(sample, axis)
    which = np.searchsorted(s_line * (n + 1) + s_start,
                            line * (n + 1) + start, side='right') - 1
    length = end - start
    fits = (s_end - s_start)[which] - length - 1
    return length, 1.0 / fits


def placements(lengths: np.ndarray, max_lag: int) -> np.ndarray:
    """For lags r = 0..max_lag: the number of segments from a voxel to
    the voxel r further on that fit in runs of these lengths."""
    counts = np.bincount(lengths, minlength=max_lag + 2).astype(np.float64)
    longer = np.cumsum(counts[::-1])[::-1]     # runs of length >= l
    # sum over runs of max(0, l - r) = sum over l > r of runs >= l
    fits = np.cumsum(longer[::-1])[::-1]
    return fits[1:max_lag + 2]


def lineal_path(phase: np.ndarray, sample: np.ndarray, axis: int,
                max_lag: int) -> np.ndarray:
    """L(r) along an axis for r = 0..max_lag voxels: the share of
    segments within the sample that lie entirely in the phase."""
    start, end, _, _ = runs(phase & sample, axis)
    fit = placements(end - start, max_lag)
    start, end, _, _ = runs(sample, axis)
    total = placements(end - start, max_lag)
    with np.errstate(invalid='ignore', divide='ignore'):
        return fit / total


def on_grid(values: np.ndarray, step: float, grid: np.ndarray
            ) -> np.ndarray:
    """values at lags 0, step, 2 step, ... interpolated onto grid; NaN
    beyond the last lag."""
    lags = np.arange(len(values)) * step
    out = np.interp(grid, lags, values)
    out[grid > lags[-1] + 1e-9 * step] = np.nan
    return out


def describe(phase: np.ndarray, sample: np.ndarray,
             spacing: tuple[float, float, float], distance: float,
             should_stop: Callable[[], bool] | None = None
             ) -> dict[str, np.ndarray] | None:
    """All the descriptors as table rows, to distance (in the units of
    spacing). None if stopped."""
    stop = should_stop or (lambda: False)
    lags = lags_for(distance, phase.shape, spacing)
    s2, pairs = two_point(phase, sample, lags)
    if stop():
        return None
    step = min(spacing)
    grid, radial = radial_average(s2, pairs, spacing, step)
    del pairs
    mx, my, mz = lags
    along = [s2[mx:, my, mz], s2[mx, my:, mz], s2[mx, my, mz:]]
    s2_rows = np.column_stack(
        [grid, radial] + [on_grid(a, s, grid) for a, s in zip(along, spacing)])

    lineal, found = [], []
    for k in range(3):
        if stop():
            return None
        lineal.append(on_grid(lineal_path(phase, sample, k, lags[k]),
                              spacing[k], grid))
        found.append(chords(phase, sample, k))
    lineal_rows = np.column_stack([grid] + lineal)

    longest = max([c.max() for c, _ in found if c.size] + [1])
    voxels = np.arange(1, longest + 1)
    shares, means = [], []
    for length, weight in found:
        counts = np.bincount(length, weight, longest + 1)[1:]
        with np.errstate(invalid='ignore', divide='ignore'):
            shares.append(100 * counts / counts.sum())
            means.append(np.sum(voxels * counts) / counts.sum())
    chord_rows = np.column_stack(
        [voxels] + [voxels * s for s in spacing] + shares)

    fraction = np.count_nonzero(phase & sample) / max(
        np.count_nonzero(sample), 1)
    summary = np.array([[fraction] +
                        [m * s for m, s in zip(means, spacing)] +
                        [c.size for c, _ in found]])
    return dict(summary=summary, s2=s2_rows, lineal=lineal_rows,
                chords=chord_rows)


class MicrostructureStatistics(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, threshold: float = 0.5,
                  phase: str = 'above', max_distance: float = 0.0
                  ) -> dict | None:
        """Two-point correlation, chord lengths and lineal path of the
        phase above or below the threshold."""
        scalars = dataset.active_scalars
        if scalars is None:
            raise RuntimeError('No scalars found!')
        if scalars.ndim != 3:
            raise RuntimeError('The volume must be 3D')
        if phase not in ('above', 'below'):
            raise RuntimeError(f"Unknown phase {phase!r}; choose 'above' or "
                               "'below'")
        self.progress.maximum = 2
        self.progress.value = 0
        self.progress.message = 'Two-point correlation'
        sample = ~np.isnan(scalars) if np.issubdtype(
            scalars.dtype, np.floating) else np.ones(scalars.shape, bool)
        with np.errstate(invalid='ignore'):
            inside = scalars < threshold if phase == 'below' else \
                scalars >= threshold
        spacing = tuple(float(s) for s in (dataset.spacing if
                        dataset.spacing is not None else (1.0, 1.0, 1.0)))
        sides = [n * s for n, s in zip(scalars.shape, spacing)]
        distance = max_distance if max_distance > 0 else min(sides) / 4
        rows = describe(inside, sample, spacing, distance,
                        lambda: self.canceled)
        if rows is None:
            return None
        self.progress.value = 2
        return {
            'statistics': tomviz.utils.make_spreadsheet(SUMMARY_COLUMNS,
                                                        rows['summary']),
            'two_point': tomviz.utils.make_spreadsheet(
                ['Distance', 'S2 (radial)'] + [f'S2 along {a}' for a in AXES],
                rows['s2'], axes_labels=('Distance', 'S2')),
            'lineal_path': tomviz.utils.make_spreadsheet(
                ['Distance'] + [f'L along {a}' for a in AXES],
                rows['lineal'], axes_labels=('Distance', 'Lineal path')),
            'chord_lengths': tomviz.utils.make_spreadsheet(
                CHORD_COLUMNS, rows['chords'],
                axes_labels=('Chord length (voxels)', 'Chords (%)')),
        }
