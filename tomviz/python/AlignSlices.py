"""Align the slices of a volume that was cut and imaged slice by slice.

Lining each slice up with the one before it lets small errors add up, so that
the whole stack drifts and round pores come out slanted. Here each slice is
matched with others up to as far away as they still show the same structure,
and the places of all slices are then solved for together, by least squares.
A match counts for as much as matches of slices so far apart agree with the
others, and a wrong one for little.

What slants through the slices cannot be told from drift by any match. Even
round pores slant a little by chance, as there are only so many. How much that
is shows in the drift of nine parts of the image, each by itself. Only
something known to be straight does better: a marker, such as an edge or a
mark milled into the sample, matched with its own average over the stack.

Slices are matched as whole images, by correlation. Sections that were laid
down by hand are turned too: then the turn is searched for in small images,
and refined in larger ones. Features (SIFT) also find turns, but were lost
after fewer slices than whole images in the FIB-SEM stacks tried.
"""

import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, NamedTuple, Sequence

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

# Slices this far apart are matched, up to the reach
DISTANCES = (1, 2, 3, 5, 8, 12, 18, 27, 40, 60)
# A match is clear if its peak is this many deviations above the other shifts
CLEAR = 6.0
# Images are matched at no more than this many pixels along x and y
MOST_PIXELS = 2048
TURNING_PIXELS = 1024
# The parts along x and y that show how sure the drift is
PARTS = 3
COARSE_PIXELS = 256
COLUMNS = ['Slice', 'Moved Along X (Pixels)', 'Moved Along Y (Pixels)',
           'Turned (Degrees)']

Progress = Callable[[float], None]


class Matches(NamedTuple):
    """Slices first and second, the turn from the first to the second in
    radians, and the shift [n, 2] after turning around the middle."""
    first: np.ndarray
    second: np.ndarray
    turn: np.ndarray
    shift: np.ndarray

    def pick(self, which: np.ndarray) -> 'Matches':
        return Matches(*(i[which] for i in self))


class Places(NamedTuple):
    """The turn [n] and shift [n, 2] that put each slice where it belongs."""
    turn: np.ndarray
    shift: np.ndarray


def cpus() -> int:
    if hasattr(os, 'sched_getaffinity'):
        return max(1, len(os.sched_getaffinity(0)))
    return os.cpu_count() or 1


def rotations(turn: np.ndarray) -> np.ndarray:
    c, s = np.cos(turn), np.sin(turn)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def binned(image: np.ndarray, by: int) -> np.ndarray:
    image = image.astype(np.float32)
    if by == 1:
        return image
    x, y = (n // by * by for n in image.shape)
    return image[:x, :y].reshape(x // by, by, y // by, by).mean((1, 3))


def details(image: np.ndarray, sigma: float) -> np.ndarray:
    """The details of an image that are some sigma in size."""
    from scipy.ndimage import gaussian_filter
    image = gaussian_filter(image, sigma) - gaussian_filter(
        image, 8 * sigma + 10)
    return np.clip(image / max(float(image.std()), 1e-12), -3, 3)


def spectrum(image: np.ndarray) -> np.ndarray:
    """The transform of an image, without what runs straight along x or y
    (curtains, charging)."""
    from scipy import fft
    window = [np.hanning(n + 2)[1:-1].astype(np.float32) for n in image.shape]
    out = fft.rfft2(image * window[0][:, None] * window[1])
    out[:2] = out[-1:] = 0
    out[:, :2] = 0
    return out / max(float(np.linalg.norm(out)), 1e-12)


def between(a: float, b: float, c: float) -> float:
    """Where the top of a parabola through three points is, from the middle
    one, which is the highest, so at most half a step."""
    bend = a - 2 * b + c
    return min(max(0.5 * (a - c) / bend, -0.5), 0.5) if bend < 0 else 0.0


def peak(here: np.ndarray, there: np.ndarray, shape: tuple[int, int],
         farthest: int) -> tuple[float, float, float, float]:
    """How clear the best shift from here to there is, how alike the images
    are then, and the shift."""
    from scipy import fft
    far = [min(farthest, n // 2 - 1) for n in shape]
    map_ = fft.irfft2(there * np.conj(here), shape)
    map_ = map_[np.ix_(*(np.arange(-f, f + 1) for f in far))]
    x, y = np.unravel_index(map_[1:-1, 1:-1].argmax(),
                            [n - 2 for n in map_.shape])
    x, y = int(x) + 1, int(y) + 1
    best = map_[x, y]
    shift = (x - far[0] + between(map_[x - 1, y], best, map_[x + 1, y]),
             y - far[1] + between(map_[x, y - 1], best, map_[x, y + 1]))
    away = map_.copy()
    around = 8
    away[max(0, x - around):x + around + 1,
         max(0, y - around):y + around + 1] = np.nan
    if np.isnan(away).all():
        return 0.0, 0.0, *shift
    spread = max(float(np.nanstd(away)), 1e-12)
    return float((best - np.nanmean(away)) / spread), float(best), *shift


class Turned:
    """A small and a larger image of a slice, to find its turn."""

    def __init__(self, image: np.ndarray, sigma: float) -> None:
        by = int(np.ceil(max(image.shape) / COARSE_PIXELS))
        self.by = by
        self.large = details(image, sigma)
        self.small = details(binned(image, by), sigma)
        self.plain = spectrum(self.small), spectrum(self.large)
        self.known: dict = {}

    def at(self, turn: float, large: bool) -> np.ndarray:
        """The transform of the image turned by some radians."""
        if large:
            return spectrum(moved(self.large, turn, np.zeros(2),
                                  self.large.shape))
        if turn not in self.known:
            self.known[turn] = spectrum(moved(
                self.small, turn, np.zeros(2), self.small.shape))
        return self.known[turn]


def match_turned(a: Turned, b: Turned, farthest: int,
                 most: float) -> tuple[float, float, tuple[float, float]]:
    """How clear the match is, the turn, and the shift after it."""
    def best_of(turns: np.ndarray, large: bool) -> tuple[float, list]:
        there = b.plain[int(large)]
        shape = (b.large if large else b.small).shape
        far = farthest if large else farthest // a.by + 2
        found = [peak(a.at(float(t), large), there, shape, far)
                 for t in turns]
        alike = [f[1] for f in found]
        i = int(np.argmax(alike))
        turn = float(turns[i])
        if 0 < i < len(turns) - 1:
            turn += between(*alike[i - 1:i + 2]) * (turns[1] - turns[0])
        return turn, found[i]

    # A pixel at the edge of the small image
    step = 2 / max(a.small.shape)
    count = int(np.ceil(most / step))
    turn, found = best_of(step * np.arange(-count, count + 1), False)
    if found[0] < CLEAR:
        return found[0], turn, (0.0, 0.0)
    turn, _ = best_of(turn + step / 3 * np.array([-1, 0, 1]), True)
    clear, _, *shift = peak(a.at(turn, True), b.plain[1], b.large.shape,
                            farthest)
    return clear, turn, tuple(shift)


class Matcher:
    """Matches slices, given as 2D images by a function of their number."""

    def __init__(self, image: Callable[[int], np.ndarray], count: int,
                 shape: tuple[int, int], most_turn: float, farthest: float,
                 sigma: float = 1.5, by: int = 1) -> None:
        most = TURNING_PIXELS if most_turn else MOST_PIXELS
        self.by = max(by, int(np.ceil(max(shape) / most)))
        self.shape = tuple(n // self.by for n in shape)
        if min(self.shape) < 16:
            raise ValueError('The area to match is too small')
        self.count, self.most_turn = count, most_turn
        self.farthest = max(2, int(np.ceil(farthest / self.by)))
        self.image, self.sigma = image, sigma
        self.known: dict = {}

    def prepare(self, i: int) -> 'Turned | np.ndarray':
        image = binned(self.image(i), self.by)
        return (Turned(image, self.sigma) if self.most_turn
                else spectrum(details(image, self.sigma)))

    def get(self, wanted: Sequence[int], pool: ThreadPoolExecutor,
            keep: int) -> None:
        new = [i for i in dict.fromkeys(wanted) if i not in self.known]
        self.known.update(zip(new, pool.map(self.prepare, new)))
        spare = [i for i in self.known if i not in set(wanted)]
        for i in spare[:max(0, len(self.known) - keep)]:
            del self.known[i]

    def one(self, pair: tuple[int, int]
            ) -> tuple[float, float, tuple[float, float]]:
        """How clear the match is, the turn, and the shift in pixels."""
        a, b = (self.known[i] for i in pair)
        if self.most_turn:
            clear, turn, shift = match_turned(a, b, self.farthest,
                                              self.most_turn)
        else:
            clear, _, *shift = peak(a, b, self.shape, self.farthest)
            turn = 0.0
        return clear, turn, tuple(self.by * i for i in shift)

    def reach(self, pool: ThreadPoolExecutor, most: int) -> int:
        """The largest distance at which half of the slices still match."""
        out = 0
        for d in DISTANCES:
            if d > min(most, self.count - 1):
                break
            starts = np.unique(np.linspace(0, self.count - 1 - d,
                                           10).astype(int))
            pairs = [(int(i), int(i) + d) for i in starts]
            self.get([i for pair in pairs for i in pair], pool, 40)
            clear = [m[0] >= CLEAR for m in pool.map(self.one, pairs)]
            if np.mean(clear) < 0.5:
                break
            out = d
        return out

    def all(self, pool: ThreadPoolExecutor, reach: int, progress: Progress,
            stop: Callable[[], bool]) -> Matches | None:
        """The clear matches of all slices up to reach apart."""
        steps = [d for d in DISTANCES if d <= reach]
        first, second, found = [], [], []
        block = pool._max_workers
        for start in range(0, self.count, block):
            if stop():
                return None
            pairs = [(j - d, j) for j in
                     range(start, min(start + block, self.count))
                     for d in steps if j >= d]
            self.get(range(max(0, start - reach),
                           min(start + block, self.count)), pool,
                     reach + block)
            for pair, match in zip(pairs, pool.map(self.one, pairs)):
                if match[0] >= CLEAR:
                    first.append(pair[0])
                    second.append(pair[1])
                    found.append(match[1:])
            progress(min(1.0, (start + block) / self.count))
        turn = np.array([m[0] for m in found], float)
        return Matches(np.array(first, int), np.array(second, int), turn,
                       np.array([m[1] for m in found], float).reshape(-1, 2))


def solve_steps(first: np.ndarray, second: np.ndarray, step: np.ndarray,
                count: int, weight: np.ndarray) -> np.ndarray:
    """The values [count, k] whose differences are step, and 0 for the first
    slice. A slice without a match is taken to not have moved."""
    from scipy.sparse import coo_matrix, vstack
    from scipy.sparse.linalg import spsolve
    n = len(first)
    rows = np.arange(n)
    a = coo_matrix((np.r_[weight, -weight],
                    (np.r_[rows, rows], np.r_[second, first])), (n, count))
    # Next to nothing against a match, but enough where there is none
    faint = 1e-4 * np.ones(count - 1)
    rows = np.arange(count - 1)
    chain = coo_matrix((np.r_[faint, -faint],
                        (np.r_[rows, rows], np.r_[rows + 1, rows])),
                       (count - 1, count))
    a = vstack([a, chain]).tocsc()[:, 1:]
    b = np.vstack([step * weight[:, None],
                   np.zeros((count - 1, step.shape[1]))])
    out = np.zeros((count, step.shape[1]))
    out[1:] = spsolve((a.T @ a).tocsc(), a.T @ b).reshape(count - 1, -1)
    return out


def solve(matches: Matches, count: int) -> Places:
    """The places of all slices that agree best with all matches."""
    first, second = matches.first, matches.second
    apart = second - first
    turn = np.zeros(count)
    out = np.zeros((count, 2))
    if not len(first):
        return Places(turn, out)

    def fit(step: np.ndarray, least: float) -> np.ndarray:
        weight = np.ones(len(first))
        for _ in range(15):
            values = solve_steps(first, second, step, count, weight)
            off = np.linalg.norm(values[second] - values[first] - step,
                                 axis=1)
            spread = np.empty(len(off))
            for d in np.unique(apart):
                spread[apart == d] = max(least,
                                         float(np.median(off[apart == d])))
            off = off / spread
            weight = 1 / spread / np.sqrt(np.maximum(1, off / 2) ** 2)
        return values

    if matches.turn.any():
        turn = -fit(matches.turn[:, None], 1e-4)[:, 0]
    back = np.einsum('nij,nj->ni', rotations(turn)[second], matches.shift)
    return Places(turn, fit(-back, 0.05))


def match_marker(image: Callable[[int], np.ndarray], places: Places,
                 middle: np.ndarray, use: tuple[int, int], farthest: float,
                 pool: ThreadPoolExecutor) -> np.ndarray:
    """How much further each slice must move, along those of x and y in use,
    for the marker in the images to be where it is in their average. middle is
    that of the images, from the middle of the scan."""
    from scipy import fft
    from scipy.ndimage import gaussian_filter
    count = len(places.turn)
    # Where the marker goes with the structure around it
    known = (rotations(places.turn) @ middle - middle + places.shift)
    images = list(pool.map(lambda i: gaussian_filter(
        image(i).astype(np.float32), 1.5), range(count)))
    # An edge as a line, as the window would hold the edge itself in place
    images = [i - gaussian_filter(i, 10) for i in images]
    shape = images[0].shape
    window = [np.hanning(n + 2)[1:-1].astype(np.float32) for n in shape]

    def seen(a: np.ndarray) -> np.ndarray:
        return fft.rfft2(a * window[0][:, None] * window[1])

    total = known - known[0]
    for _ in range(5):
        average = seen(np.mean(list(pool.map(
            lambda i: moved(images[i], 0.0, total[i], shape),
            range(count))), axis=0))
        found = np.array(list(pool.map(
            lambda i: peak(seen(images[i]), average, shape, int(farthest)),
            range(count))))[:, 2:]
        total = np.where(use, found, total)
    return total - known


def moved(image: np.ndarray, turn: float, shift: np.ndarray,
          shape: tuple[int, ...], order: int = 1,
          outside: float | None = None) -> np.ndarray:
    """An image turned around its middle and shifted."""
    from scipy.ndimage import affine_transform
    if not turn and not np.any(shift):
        return image
    middle = (np.array(shape) - 1) / 2
    back = rotations(np.array(-turn))
    return affine_transform(
        image, back, middle - back @ (middle + shift), order=order,
        mode='nearest' if outside is None else 'constant',
        cval=outside or 0.0)


def common(places: Places, shape: tuple[int, ...]) -> tuple[slice, slice]:
    """The largest box, by trimming its sides, that all moved slices fill."""
    middle = (np.array(shape) - 1) / 2
    low, high = np.zeros(2), np.array(shape, float) - 1
    corners = np.array([(x, y) for x in (-1, 1) for y in (-1, 1)]) * middle
    at = np.einsum('nij,mj->nmi', rotations(places.turn), corners
                   ) + places.shift[:, None] + middle
    for axis in (0, 1):
        ends = corners[:, axis] > 0
        low[axis] = max(0.0, at[:, ~ends, axis].max())
        high[axis] = min(shape[axis] - 1.0, at[:, ends, axis].min())
    low, high = np.ceil(low - 1e-3).astype(int), np.floor(
        high + 1e-3).astype(int)
    return slice(low[0], high[0] + 1), slice(low[1], high[1] + 1)


def box(area: Sequence[int], length: int, name: str) -> slice:
    first, last = (int(i) for i in area)
    last = min(last, length - 1) if last > 0 else length - 1
    if not 0 <= first < last:
        raise ValueError(f'{name} {first} to {last} do not fit a scan of '
                         f'{length} pixels')
    return slice(first, last + 1)


def slow_part(shift: np.ndarray, slices: float) -> np.ndarray:
    """The drift without the jumps: the shifts smoothed along the stack,
    continued straight at its ends."""
    from scipy.ndimage import gaussian_filter1d
    n = len(shift)
    pad = min(n - 1, int(4 * slices))
    ends = [2 * shift[:1] - shift[pad:0:-1],
            2 * shift[-1:] - shift[-2:-pad - 2:-1]]
    long = np.concatenate([ends[0], shift, ends[1]])
    return gaussian_filter1d(long, slices, axis=0)[pad:pad + n]


class AlignSlices(tomviz.operators.CancelableOperator):

    def matches(self, scan: np.ndarray, area: tuple[slice, slice],
                most_turn: float, farthest: float, reach: int,
                pool: ThreadPoolExecutor, part: Progress
                ) -> tuple[Matches, int, list[Matches]] | None:
        """The matches, how far they reach, and those of parts of the area."""
        def matcher(x: slice, y: slice) -> Matcher:
            return Matcher(lambda i: scan[x, y, i], scan.shape[2],
                           (x.stop - x.start, y.stop - y.start), most_turn,
                           farthest)

        def stopped() -> bool:
            return self.canceled

        whole = matcher(*area)
        if not reach:
            reach = whole.reach(pool, DISTANCES[-1])
            if not reach:
                raise ValueError('Slices do not match the ones next to them. '
                                 'Try another area, or a longer Largest Jump.')
        found = whole.all(pool, reach, lambda p: part(p / 2), stopped)
        if found is None:
            return None
        sides = [[slice(int(a), int(b)) for a, b in zip(
            *(np.linspace(s.start, s.stop, PARTS + 1)[i:PARTS + i]
              for i in (0, 1)))] for s in area]
        parts: list[Matches] = []
        if most_turn or min(s.stop - s.start for side in sides
                            for s in side) < 64 * whole.by:
            return found, reach, parts
        for k, (x, y) in enumerate((x, y) for x in sides[0]
                                   for y in sides[1]):
            some = matcher(x, y).all(
                pool, reach, lambda p: part((1 + (k + p) / PARTS ** 2) / 2),
                stopped)
            if some is None:
                return None
            # A part without matches from slice to slice drifts by itself
            if (some.second - some.first == 1).sum() > 0.9 * scan.shape[2]:
                parts.append(some)
        return found, reach, parts

    def transform(self, dataset: Dataset, most_turn: float = 0.0,
                  reach: int = 0, largest_jump: float = 50.0,
                  area_x: Sequence[int] = (0, 0),
                  area_y: Sequence[int] = (0, 0), drift: str = 'remove',
                  drift_slices: float = 10.0, marker: str = 'none',
                  marker_x: Sequence[int] = (0, 0),
                  marker_y: Sequence[int] = (0, 0),
                  crop: bool = True) -> dict | None:
        """Align Slices: see the description in AlignSlices.json."""
        scan = dataset.active_scalars
        if scan.ndim != 3 or scan.shape[2] < 3:
            raise ValueError('Expected a stack of at least 3 slices')
        count = scan.shape[2]
        self.progress.maximum = 100
        area = box(area_x, scan.shape[0], 'X'), box(area_y, scan.shape[1],
                                                    'Y')

        def part(done: float) -> None:
            self.progress.value = int(60 * done)

        with ThreadPoolExecutor(min(8, cpus())) as pool:
            out = self.matches(scan, area, np.radians(most_turn),
                               largest_jump, reach, pool, part)
            if out is None:
                return None
            found, reach, parts = out
            places = solve(found, count)
            # Turns are around the middle of the scan and not of the area
            middle = np.array([(s.start + s.stop - 1) / 2 for s in area]) - (
                np.array(scan.shape[:2]) - 1) / 2
            there = middle - rotations(places.turn) @ middle + places.shift
            places = places._replace(shift=there - there[0])
            self.report(found, places, count, reach, parts)
            if marker != 'none':
                places = self.to_marker(scan, places, marker, (
                    box(marker_x, scan.shape[0], 'Marker X'),
                    box(marker_y, scan.shape[1], 'Marker Y')),
                    largest_jump, pool)
            elif drift == 'keep':
                places = places._replace(shift=places.shift - slow_part(
                    places.shift, drift_slices))
            keep = common(places, scan.shape[:2]) if crop else (
                slice(None), slice(None))
            if crop and min(s.stop - s.start - n / 2 for s, n in
                            zip(keep, scan.shape)) < 0:
                warnings.warn('Less than half of the image is in all slices, '
                              'so it was not cropped.')
                keep = slice(None), slice(None)
            if not self.move(dataset, places, keep, pool):
                return None
        self.progress.value = 100
        table = np.column_stack([np.arange(count), places.shift,
                                 np.degrees(places.turn)])
        return {
            'moves': tomviz.utils.make_spreadsheet(COLUMNS, table),
            'path': tomviz.utils.make_spreadsheet(
                COLUMNS[:3], table[:, :3],
                axes_labels=('Slice', 'Moved (Pixels)')),
        }

    @staticmethod
    def report(found: Matches, places: Places, count: int, reach: int,
               parts: list[Matches]) -> None:
        steps = np.linalg.norm(np.diff(places.shift, axis=0), axis=1)
        print(f'Slices were matched up to {reach} apart. The largest jump '
              f'was {steps.max():.1f} pixels, at slice '
              f'{int(steps.argmax()) + 1}.')
        lonely = np.setdiff1d(np.arange(1, count),
                              np.r_[found.first, found.second])
        if len(lonely):
            warnings.warn(f'{len(lonely)} slices match no other one, such as '
                          f'slice {lonely[0]}. They were moved with their '
                          'neighbors. Consider Delete Slices.')
        end = places.shift[-1]
        print('From the first to the last slice they moved by '
              f'{end[0]:.1f} pixels along x and {end[1]:.1f} along y.')
        if len(parts) < PARTS:
            return
        ends = np.array([solve(i, count).shift[-1] for i in parts])
        unsure = 2 * ends.std(axis=0, ddof=1) / np.sqrt(len(parts))
        print(f'This is sure to about {unsure[0]:.1f} and {unsure[1]:.1f} '
              'pixels, as parts of the image agree. If the structure slants, '
              'only a marker can show it.')

    @staticmethod
    def to_marker(scan: np.ndarray, places: Places, way: str,
                  area: tuple[slice, slice], farthest: float,
                  pool: ThreadPoolExecutor) -> Places:
        middle = np.array([(s.start + s.stop - 1) / 2 for s in area]) - (
            np.array(scan.shape[:2]) - 1) / 2
        use = {'x': (1, 0), 'y': (0, 1), 'both': (1, 1)}[way]
        more = match_marker(lambda i: scan[(*area, i)], places, middle, use,
                            farthest, pool)
        shift = places.shift + more
        print('The marker moved the last slice by '
              f'{more[-1][0] - more[0][0]:.1f} pixels along x and '
              f'{more[-1][1] - more[0][1]:.1f} along y against the '
              'structure around it.')
        return places._replace(shift=shift - shift[0])

    def move(self, dataset: Dataset, places: Places,
             keep: tuple[slice, slice], pool: ThreadPoolExecutor) -> bool:
        names = dataset.scalars_names
        done = {}
        for k, name in enumerate(names):
            scan = dataset.scalars(name)
            shape = scan.shape[:2]
            size = [len(range(*s.indices(n))) for s, n in zip(keep, shape)]
            out = np.empty((*size, scan.shape[2]), scan.dtype, order='F')

            def one(i: int) -> None:
                if self.canceled:
                    return
                image = scan[:, :, i]
                low, high = image.min(), image.max()
                new = moved(image.astype(np.float32), places.turn[i],
                            places.shift[i], shape, 3, float(low))[keep]
                new = np.clip(new, low, high)
                if np.issubdtype(scan.dtype, np.integer):
                    new = np.rint(new)
                out[:, :, i] = new

            for i, _ in enumerate(pool.map(one, range(scan.shape[2]))):
                self.progress.value = int(60 + 40 * (
                    k + (i + 1) / scan.shape[2]) / len(names))
            if self.canceled:
                return False
            done[name] = out
        # All at the end, so that canceling does not leave different sizes
        for name, out in done.items():
            dataset.set_scalars(name, out)
        return True
