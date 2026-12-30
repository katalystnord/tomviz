"""FRET efficiency from three images: sensitized emission.

Donor D (donor light under donor excitation), FRET F (acceptor light under
donor excitation) and acceptor A (acceptor light under acceptor excitation).
F also holds donor light that reaches its detector and light of acceptors that
the donor excitation excites directly. Without these it is the sensitized
emission, and the efficiency follows from it and the donor light it cost:

    S = F - d D - a A        E = S / (S + G D)

d is F / D in a scan with only the donor and a is F / A in one with only the
acceptor. G is how much sensitized emission is seen for the donor light lost
(Zal and Gascoigne 2004). It comes from a sample of known efficiency.

The numbers for a whole scan are ratios of sums over the cell, not means of
the ratios of the voxels, which are off where there is little light.

The images often come from two halves of a camera, or two cameras, and are a
pixel or two apart, by more at one side than at the other. That gives a false
rim of high efficiency along one side of everything, so the donor and acceptor
images are first moved onto the FRET image.
"""

import warnings
from typing import Iterator

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

COLUMNS = ['Time Point', 'Time (s)', 'FRET Efficiency (%)', 'Donor', 'FRET',
           'Acceptor', 'Sensitized Emission']
# The share of the scan taken for its background
DARKEST = 2.0
# What no FRET is in the map, to tell it from what is outside of the cell
LEAST = 0.002
# Images less alike than this show different things and are not aligned
ALIKE = 0.5
# Images are not further apart than this share of their size
FARTHEST = 0.05


def smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    """Smoothed along x and y."""
    from scipy.ndimage import gaussian_filter
    a = a.astype(np.float32)
    return gaussian_filter(a, (sigma, sigma, 0)) if sigma > 0 else a


def background(a: np.ndarray) -> float:
    """The light where there is nothing: smoothed first, as noise makes the
    darkest voxels darker than that."""
    return float(np.percentile(smooth(a[:, :, a.shape[2] // 2, None], 2.0),
                               DARKEST))


def moved(a: np.ndarray, motion: np.ndarray) -> np.ndarray:
    """Each slice moved: by the first two of motion in pixels, and by the
    others for what differs from the center to the edge (turn and stretch)."""
    from scipy.ndimage import affine_transform
    if not motion.any():
        return a
    center = (np.array(a.shape[:2]) - 1) / 2
    matrix = np.eye(2) + motion[2:].reshape(2, 2) / (max(a.shape[:2]) / 2)
    offset = center - matrix @ center + motion[:2]
    out = np.empty_like(a)
    for z in range(a.shape[2]):
        out[:, :, z] = affine_transform(a[:, :, z], matrix, offset, order=1,
                                        mode='nearest')
    return out


def outlines(a: np.ndarray, sigma: float) -> np.ndarray:
    """The shapes in an image, with faint ones and bright ones alike."""
    a = smooth(a[:, :, None], sigma)[:, :, 0]
    low, high = np.percentile(a, (DARKEST, 99.5))
    a = np.log1p(np.clip(a - low, 0, None) / max(0.05 * (high - low), 1e-6))
    return (a - a.mean()) / max(float(a.std()), 1e-6)


def find_motion(image: np.ndarray, onto: np.ndarray) -> np.ndarray | None:
    """The motion that brings a 2D image onto another, by least squares: first
    a shift, and then turn and stretch too. None if they are not alike."""
    size = np.array(onto.shape)
    y, x = ((np.indices(onto.shape) - (size[:, None, None] - 1) / 2) /
            (size.max() / 2))
    motion = np.zeros(6)
    for sigma, free in ((8, 2), (4, 2), (2, 6), (1.5, 6)):
        start, goal = outlines(image, sigma), outlines(onto, sigma)
        for _ in range(20):
            now = moved(start[:, :, None], motion)[:, :, 0]
            down, right = np.gradient(now)
            slopes = np.stack([i.ravel() for i in (
                down, right, down * y, down * x, right * y,
                right * x)[:free]]).astype(np.float64)
            square = slopes @ slopes.T
            # Little to go by at the edges means little turn and stretch
            hold = 1e-3 * np.trace(square) / free * (np.arange(free) > 1)
            step = np.linalg.lstsq(square + np.diag(hold),
                                   slopes @ (goal - now).ravel(),
                                   rcond=None)[0]
            motion[:free] += step
            if np.abs(motion).max() > FARTHEST * size.max():
                return None
            if np.abs(step).max() < 0.005:
                break
    alike = float((moved(start[:, :, None], motion)[:, :, 0] * goal).mean())
    return motion if alike > ALIKE else None


def farthest(motion: np.ndarray, shape: tuple[int, ...]) -> float:
    """How far the corner that moves most moves, in pixels."""
    corners = np.array([(y, x) for y in (-1, 1) for x in (-1, 1)])
    corners = corners * np.array(shape[:2]) / max(shape[:2])
    way = motion[:2] + corners @ motion[2:].reshape(2, 2).T
    return float(np.hypot(*way.T).max())


def cell(light: np.ndarray) -> float:
    """The threshold between the background and the cell, by its triangle."""
    from skimage.filters import threshold_triangle
    return float(threshold_triangle(light))


def saturated(a: np.ndarray) -> float:
    """The share of voxels, in %, at the highest value of the scan, if these
    are so many that the detector must have been full."""
    count = int((a == a.max()).sum())
    share = 100 * count / a.size
    return share if a.max() > a.min() and count > 9 and share > 0.01 else 0.0


def ratio(top: np.ndarray, bottom: np.ndarray, where: np.ndarray) -> float:
    whole = float(bottom[where].sum(dtype=np.float64))
    if whole <= 0:
        raise ValueError('There is no light to measure in the cell')
    return float(top[where].sum(dtype=np.float64)) / whole


def pixel_ratio(top: np.ndarray, bottom: np.ndarray, where: np.ndarray,
                most: float) -> np.ndarray:
    """Up to most and at least a little in the cell, and 0 outside of it."""
    out = np.zeros(top.shape, np.float32, order='F')
    where = where & (bottom > 0)
    np.divide(top, bottom, out=out, where=where)
    return np.clip(out, LEAST, most, out=out, where=where)


def choose(dataset: Dataset, count: int,
           wanted: tuple[str | None, ...]) -> list[str]:
    """The names of the donor, FRET and acceptor images: those wanted, or the
    first two and the last of the scan."""
    own = dataset.scalars_names[:len(dataset.scalars_names) // count]
    if len(own) < 3:
        raise ValueError('FRET needs three images: donor, FRET and '
                         f'acceptor. This scan has {len(own)}.')
    names = [name or other for name, other in
             zip(wanted, (own[0], own[1], own[-1]))]
    if len(set(names)) != 3:
        raise ValueError('Donor, FRET and acceptor must be three '
                         'different images')
    for name in names:
        share = saturated(dataset.scalars(name))
        if share:
            warnings.warn(f'{share:.2f}% of {name} is at its highest '
                          'value. If the detector was full there, the '
                          'efficiency is wrong at these places.')
    return names


def parts(three: list[np.ndarray], scan: str,
          constants: tuple[float, float, float]
          ) -> tuple[np.ndarray, np.ndarray]:
    """What to divide by what. The second is also the light that shows where
    the cell is."""
    donor, fret, acceptor = three
    if scan == 'donor':
        return fret, donor
    if scan == 'acceptor':
        return fret, acceptor
    d, a, g = constants
    sensitized = fret - d * donor - a * acceptor
    if scan == 'linked':
        return sensitized, donor
    return sensitized, sensitized + g * donor


class FRETEfficiency(tomviz.operators.CancelableOperator):

    def align(self, dataset: Dataset, names: list[str],
              count: int) -> list[np.ndarray]:
        """The motions of donor, FRET and acceptor, the same for all time
        points as they are of the microscope and not of the sample."""
        flat = [np.mean([dataset.scalars(f'{name} @{t + 1}' if t else name)
                         .mean(axis=2, dtype=np.float32)
                         for t in range(count)], axis=0) for name in names]
        motions = [np.zeros(6) for _ in names]
        if min(flat[1].shape) < 32:
            return motions
        for i, what in ((0, 'donor'), (2, 'acceptor')):
            motion = find_motion(flat[i], flat[1])
            if motion is None:
                print(f'The {what} image is too unlike the FRET image to be '
                      'aligned with it, and was not moved.')
                continue
            far = farthest(motion, flat[1].shape)
            # So small a motion would only blur
            if far < 0.25:
                print(f'The {what} image is in place.')
                continue
            motions[i] = motion
            print(f'The {what} image was moved by up to {far:.1f} pixels '
                  'onto the FRET image.')
        return motions

    def images(self, dataset: Dataset, names: list[str], count: int,
               motions: list[np.ndarray], subtract: bool,
               smoothing: float) -> Iterator[list[np.ndarray]]:
        """Donor, FRET and acceptor of each time point, prepared."""
        for t in range(count):
            out = []
            for name, motion in zip(names, motions):
                raw = dataset.scalars(f'{name} @{t + 1}' if t else name)
                a = smooth(moved(raw.astype(np.float32), motion), smoothing)
                out.append(a - background(raw) if subtract else a)
            yield out

    def transform(self, dataset: Dataset, scan: str = 'sample',
                  donor: str | None = None, fret: str | None = None,
                  acceptor: str | None = None, donor_bleed: float = 0.0,
                  acceptor_bleed: float = 0.0, g_factor: float = 1.0,
                  known_efficiency: float = 30.0, align_images: bool = True,
                  smoothing: float = 1.0,
                  subtract_background: bool = True,
                  threshold: float = 0.0) -> dict | None:
        """FRET Efficiency: see the description in FRETEfficiency.json."""
        times = dataset.metadata.get('time_points') or [float('nan')]
        count = len(times)
        names = choose(dataset, count, (donor, fret, acceptor))
        self.progress.maximum = 2 * count
        constants = (donor_bleed, acceptor_bleed, g_factor)
        motions = self.align(dataset, names, count) if align_images else [
            np.zeros(6)] * 3

        def prepared() -> Iterator[list[np.ndarray]]:
            return self.images(dataset, names, count, motions,
                               subtract_background, smoothing)

        # One cell for all time points, from the light of all of them, so that
        # a change over time is one of the efficiency and not of the place
        light = None
        for three in prepared():
            if self.canceled:
                return None
            bottom = parts(three, scan, constants)[1]
            light = bottom / count if light is None else light + bottom / count
            self.progress.value += 1
        limit = threshold if threshold > 0 else cell(light)
        inside = light > limit
        if not inside.any():
            raise ValueError(f'Nothing is brighter than {limit:.4g}')

        name = 'Bleed-Through' if scan in ('donor', 'acceptor') else (
            'Sensitized / Donor' if scan == 'linked' else 'FRET Efficiency')
        child = dataset.create_child_dataset()
        rows, ranges = [], []
        most = 1.0 if scan == 'sample' else float('inf')
        for t, three in enumerate(prepared()):
            if self.canceled:
                return None
            top, bottom = parts(three, scan, constants)
            value = ratio(top, bottom, inside)
            seconds = times[t] - times[0]
            rows.append([t + 1, seconds, 100 * value,
                         *(float(i[inside].mean()) for i in three),
                         float(top[inside].mean())])
            # A cell that moves is not everywhere at all times
            here = inside & (bottom > limit / 2)
            values = pixel_ratio(top, bottom, here, most)
            child.set_scalars(f'{name} @{t + 1}' if t else name, values)
            if (values > 0).any():
                ranges.append(np.percentile(values[values > 0], (2, 98)))
            self.progress.value += 1
        child.active_name = name
        child.metadata = dict(child.metadata, map_range=[
            float(np.min(ranges)), float(np.max(ranges))])
        if count > 1:
            child.metadata['time_points'] = list(times)

        table = np.array(rows)
        self.report(scan, table, known_efficiency, constants)
        columns = list(COLUMNS)
        if scan != 'sample':
            columns[2] = f'{name} (%)'
        return {
            'efficiency': child,
            'over_time': self.curve(table, columns[2]),
            'numbers': tomviz.utils.make_spreadsheet(columns, table),
        }

    @staticmethod
    def curve(table: np.ndarray, label: str):
        timed = len(table) > 1 and bool(np.isfinite(table[:, 1]).all())
        x = 'Time (s)' if timed else 'Time Point'
        return tomviz.utils.make_spreadsheet(
            [x, label], table[:, [1 if timed else 0, 2]],
            axes_labels=(x, label))

    @staticmethod
    def report(scan: str, table: np.ndarray, known: float,
               constants: tuple[float, float, float]) -> None:
        values = table[:, 2] / 100
        if scan == 'donor':
            print(f'Donor Bleed-Through is {values.mean():.3f}. Enter it for '
                  'your samples.')
            return
        if scan == 'acceptor':
            print(f'Acceptor Bleed-Through is {values.mean():.3f}. Enter it '
                  'for your samples.')
            return
        if scan == 'linked':
            share = known / 100
            print(f'G Factor is {values.mean() * (1 - share) / share:.3f} for '
                  f'an efficiency of {known:g}%. Enter it for your samples.')
            return

        def at(t: int) -> str:
            seconds = table[t, 1]
            when = f'{seconds:.0f} s' if np.isfinite(
                seconds) else f'time point {t + 1}'
            return f'{100 * values[t]:.1f}% at {when}'

        if len(table) == 1:
            print(f'FRET efficiency is {100 * values[0]:.1f}%.')
        else:
            print(f'FRET efficiency is {at(0)} and {at(len(table) - 1)}. '
                  f'Highest is {at(int(values.argmax()))}, lowest '
                  f'{at(int(values.argmin()))}.')
        d, a, g = constants
        if d == 0 or a == 0:
            warnings.warn('A bleed-through is 0, so light that is not FRET is '
                          'counted as FRET. Measure it with a scan of only '
                          'that dye.')
        if g == 1:
            warnings.warn('G Factor is 1, so the efficiency can be compared '
                          'between scans with the same settings but is not '
                          'the true one.')
