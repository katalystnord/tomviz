"""Local fiber orientation from the structure tensor.

At each voxel, the gradient of the volume (Gaussian derivatives at the
noise scale) gives the outer product g g^T; averaged over a Gaussian
neighbourhood (the integration scale) this is the structure tensor S.
Along a fiber the grey values hardly change, so the fiber's direction
is the eigenvector of S's smallest eigenvalue l1. Across a fiber they
change in every direction, so the other two, l2 and l3, are large.
The anisotropy (l2 - l1) / l3 is near 1 where there is one clear
direction, and near 0 where there is none: uniform regions, isotropic
texture, or flat layers (where l1 and l2 are both small), which have no
single direction in their plane. Voxels with no direction at all, such
as uniform regions or those near NaN, get direction 0.

The structure tensor as in Jeppesen et al., Composites Part A
149:106541 (2021). The orientation tensor a_ij is the mean of v_i v_j
over the measured voxels, the summary that fiber composite models take
(Advani and Tucker, J. Rheol. 31:751, 1987).

The volume is processed in cubic tiles with enough overlap that the
result is the same as for the whole volume at once.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable
import os

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

AXES = ('x', 'y', 'z')
# The side of a tile's core: at least this, and at least 4 times the
# overlap, so that the overlap costs at most about (1.5)^3
MIN_TILE = 64
# Voxels per eigenvector computation, which works in float64
EIGEN_CHUNK = 1 << 18
# Gaussian kernels reach this many standard deviations (scipy's default)
TRUNCATE = 4.0
# Below this the derivative kernel is no longer a smooth Gaussian one:
# a central difference from 0.125, nothing at all below
MIN_NOISE = 0.3
# Tiles are made smaller, down to this, to give every thread work
SMALLEST_TILE = 16
COLUMNS = ['a_xx', 'a_yy', 'a_zz', 'a_xy', 'a_xz', 'a_yz',
           'Principal X', 'Principal Y', 'Principal Z',
           'Mean Angle to Axis', 'Mean Anisotropy', 'Voxels Measured']


def smallest_eigenvector(s: list[np.ndarray]) -> tuple[np.ndarray, ...]:
    """For symmetric 3x3 matrices given as [s00, s11, s22, s01, s02, s12],
    the unit eigenvector of the smallest eigenvalue (3, ...), and the
    three eigenvalues from the smallest up, in closed form (the trigonometric
    solution of the characteristic cubic). The vector is 0 where the
    matrix is 0."""
    a00, a11, a22, a01, a02, a12 = (np.asarray(x, dtype=np.float64)
                                    for x in s)
    q = (a00 + a11 + a22) / 3
    b00, b11, b22 = a00 - q, a11 - q, a22 - q
    p2 = (b00 * b00 + b11 * b11 + b22 * b22 +
          2 * (a01 * a01 + a02 * a02 + a12 * a12)) / 6
    p = np.sqrt(p2)
    det = (b00 * (b11 * b22 - a12 * a12) - a01 * (a01 * b22 - a12 * a02) +
           a02 * (a01 * a12 - b11 * a02))
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.nan_to_num(det / (2 * p * p2))
    phi = np.arccos(np.clip(r, -1, 1)) / 3
    largest = q + 2 * p * np.cos(phi)
    smallest = q + 2 * p * np.cos(phi + 2 * np.pi / 3)
    middle = 3 * q - largest - smallest
    # The eigenvector is orthogonal to the rows of S - l1 I: the largest
    # cross product of two of them is the most accurate
    rows = [np.stack([a00 - smallest, a01, a02]),
            np.stack([a01, a11 - smallest, a12]),
            np.stack([a02, a12, a22 - smallest])]
    crosses = [np.cross(rows[0], rows[1], axis=0),
               np.cross(rows[0], rows[2], axis=0),
               np.cross(rows[1], rows[2], axis=0)]
    norms = np.stack([(c * c).sum(axis=0) for c in crosses])
    best = np.argmax(norms, axis=0)
    vector = np.choose(best, crosses)
    vector /= np.sqrt(np.maximum(np.choose(best, norms), 1e-300))
    return vector, smallest, middle, largest


class _Stopped(Exception):
    pass


def _reach(sigma: float) -> int:
    """How far a Gaussian reaches, in voxels (at least scipy's radius)."""
    return int(np.ceil(TRUNCATE * sigma))


def _halo(noise: float, scale: float) -> int:
    """How far the two Gaussians reach together, in voxels."""
    return _reach(noise) + _reach(scale) + 1


def _gaussian(block: np.ndarray, sigma: float, order: list[int],
              keep: tuple[slice, slice, slice]) -> np.ndarray:
    """block filtered by a Gaussian (or its derivatives, of these orders
    per axis), only where keep says. As scipy's gaussian_filter, one axis
    after another, but each axis is cropped once it is filtered, so that
    the later passes do less work."""
    from scipy import ndimage

    for axis in range(3):
        block = ndimage.gaussian_filter1d(
            block, sigma, axis=axis, order=order[axis], mode='nearest',
            truncate=TRUNCATE)
        crop = [slice(None)] * 3
        crop[axis] = keep[axis]
        block = block[tuple(crop)]
    return block


def _tile(volume: np.ndarray, noise: float, scale: float,
          core: tuple[slice, slice, slice],
          should_stop: Callable[[], bool] | None = None
          ) -> tuple[np.ndarray, np.ndarray]:
    """Direction (3, *core shape) and anisotropy of the voxels in core,
    from the tile with its overlap. Raises _Stopped if stopped."""
    def check() -> None:
        if should_stop is not None and should_stop():
            raise _Stopped

    def grow(region: tuple[slice, ...], by: int) -> tuple[slice, ...]:
        return tuple(slice(max(0, r.start - by), min(n, r.stop + by))
                     for r, n in zip(region, volume.shape))

    def within(region: tuple[slice, ...], outer: tuple[slice, ...]
               ) -> tuple[slice, slice, slice]:
        return tuple(slice(r.start - o.start, r.stop - o.start)
                     for r, o in zip(region, outer))

    # The gradient is needed where the integration Gaussian reaches
    middle = grow(core, _reach(scale))
    outer = grow(middle, _reach(noise) + 1)
    block = np.asarray(volume[outer], dtype=np.float32)
    gradient = []
    for axis in range(3):
        order = [0, 0, 0]
        order[axis] = 1
        gradient.append(_gaussian(block, noise, order,
                                  within(middle, outer)))
        check()
    del block
    tensor = []
    for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        product = gradient[i] * gradient[j]
        tensor.append(_gaussian(product, scale, [0, 0, 0],
                                within(core, middle)).ravel())
        check()
    del gradient
    shape = tuple(c.stop - c.start for c in core)
    vector = np.empty((3, tensor[0].size), dtype=np.float32)
    anisotropy = np.empty(tensor[0].size, dtype=np.float32)
    for k in range(0, tensor[0].size, EIGEN_CHUNK):
        part = slice(k, k + EIGEN_CHUNK)
        v, smallest, middle, largest = smallest_eigenvector(
            [t[part] for t in tensor])
        with np.errstate(invalid='ignore', divide='ignore'):
            a = np.where(largest > 0, (middle - smallest) / largest, 0)
        # NaN in the volume spreads as far as the Gaussians reach
        bad = ~(np.isfinite(a) & np.isfinite(v).all(axis=0))
        v[:, bad] = 0
        a[bad] = 0
        vector[:, part] = v
        anisotropy[part] = np.clip(a, 0, 1)
    return vector.reshape((3, *shape)), anisotropy.reshape(shape)


def orientation(volume: np.ndarray, noise: float = 1.0,
                scale: float = 4.0, threads: int = 1,
                progress: Callable[[float], None] | None = None,
                should_stop: Callable[[], bool] | None = None
                ) -> tuple[np.ndarray, np.ndarray] | None:
    """Fiber direction (3, *volume.shape, unit vectors, 0 where there is
    no gradient at all) and anisotropy (volume.shape) of a 3D volume, as
    float32, each component in Fortran order. noise and scale are the
    standard deviations of the derivative and integration Gaussians, in
    voxels. None if stopped."""
    if volume.ndim != 3:
        raise ValueError('The volume must be 3D')
    if noise < MIN_NOISE:
        raise ValueError(f'The noise scale must be at least {MIN_NOISE} '
                         'voxel')
    if scale <= 0:
        raise ValueError('The integration scale must be positive')

    def pieces(side: int) -> list[int]:
        return [-(-n // side) for n in volume.shape]

    side = max(MIN_TILE, 4 * _halo(noise, scale))
    # Smaller tiles, at the cost of more overlap, so that every thread
    # has work and a stop is noticed soon
    while side > SMALLEST_TILE and np.prod(pieces(side)) < threads:
        side = max(SMALLEST_TILE, side * 3 // 4)
    # Each axis in equal pieces about side long
    cuts = [np.linspace(0, n, k + 1).astype(int)
            for n, k in zip(volume.shape, pieces(side))]
    tiles = [(slice(x0, x1), slice(y0, y1), slice(z0, z1))
             for z0, z1 in zip(cuts[2][:-1], cuts[2][1:])
             for y0, y1 in zip(cuts[1][:-1], cuts[1][1:])
             for x0, x1 in zip(cuts[0][:-1], cuts[0][1:])]
    # Each component contiguous, in Fortran order
    direction = np.moveaxis(np.zeros((*volume.shape, 3), dtype=np.float32,
                                     order='F'), 3, 0)
    anisotropy = np.zeros(volume.shape, dtype=np.float32, order='F')

    def work(core: tuple[slice, slice, slice]) -> None:
        v, w = _tile(volume, noise, scale, core, should_stop)
        direction[(slice(None), *core)] = v
        anisotropy[core] = w

    with ThreadPoolExecutor(threads) as pool:
        futures = [pool.submit(work, core) for core in tiles]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                if progress is not None:
                    progress(done / len(tiles))
        except _Stopped:
            return None
        finally:
            # On a stop or an error, do not start the tiles left
            for f in futures:
                f.cancel()
    return direction, anisotropy


def summary(direction: np.ndarray, anisotropy: np.ndarray,
            measured: np.ndarray, axis: int) -> np.ndarray:
    """A row of COLUMNS over the measured voxels."""
    # In Fortran order these are views, and indexing them is fast
    measured = measured.ravel(order='F')
    flat = [d.ravel(order='F') for d in direction]
    anisotropy = anisotropy.ravel(order='F')
    a = np.zeros((3, 3))
    angle = mean_anisotropy = 0.0
    count = 0
    # In pieces, to keep the float64 copies small
    for start in range(0, measured.size, EIGEN_CHUNK):
        part = slice(start, start + EIGEN_CHUNK)
        keep = measured[part]
        v = np.stack([d[part][keep] for d in flat]).astype(np.float64)
        a += v @ v.T
        angle += np.degrees(np.arccos(np.clip(np.abs(v[axis]), 0, 1))).sum()
        mean_anisotropy += anisotropy[part][keep].sum(dtype=np.float64)
        count += v.shape[1]
    if count == 0:
        return np.array([[np.nan] * (len(COLUMNS) - 1) + [0]])
    a /= count
    principal = np.linalg.eigh(a)[1][:, -1]
    principal *= np.sign(principal[axis]) or 1
    return np.array([[a[0, 0], a[1, 1], a[2, 2], a[0, 1], a[0, 2],
                      a[1, 2], *principal, angle / count,
                      mean_anisotropy / count, count]])


class FiberOrientation(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, noise_scale: float = 1.0,
                  integration_scale: float = 4.0, axis: str = 'z',
                  phase: str = 'all', threshold: float = 0.5,
                  min_anisotropy: float = 0.0,
                  max_threads: int = 8) -> dict | None:
        """Measure the local fiber orientation with the structure
        tensor."""
        scalars = dataset.active_scalars
        if scalars is None:
            raise RuntimeError('No scalars found!')
        if axis not in AXES:
            raise RuntimeError(f"Unknown axis {axis!r}; choose 'x', 'y' "
                               "or 'z'")
        if phase not in ('all', 'above', 'below'):
            raise RuntimeError(f"Unknown phase {phase!r}; choose 'all', "
                               "'above' or 'below'")
        spacing = dataset.spacing
        if spacing is not None and not np.allclose(spacing, spacing[0],
                                                   rtol=1e-3, atol=0):
            raise RuntimeError(
                'Fiber orientation needs cubic voxels, but the voxel size '
                f'is {tuple(spacing)}; resample the volume first')
        self.progress.maximum = 100
        self.progress.value = 0
        self.progress.message = 'Measuring the fiber orientation'

        def progress(fraction: float) -> None:
            self.progress.value = int(round(95 * fraction))

        threads = max(1, min(max_threads, os.cpu_count() or 1))
        try:
            result = orientation(scalars, noise_scale, integration_scale,
                                 threads, progress, lambda: self.canceled)
        except ValueError as e:
            raise RuntimeError(str(e)) from e
        if result is None:
            return None
        direction, anisotropy = result
        k = AXES.index(axis)
        # A direction has no sign: point every vector along +axis
        np.negative(direction, out=direction, where=direction[k] < 0)
        angle = np.degrees(np.arccos(np.clip(direction[k], 0, 1)))
        angle = np.asfortranarray(angle, dtype=np.float32)
        # No direction, no angle
        found = np.any(direction != 0, axis=0)
        angle[~found] = np.nan

        measured = anisotropy >= min_anisotropy
        measured &= found
        if phase == 'above':
            measured &= scalars >= threshold
        elif phase == 'below':
            measured &= scalars < threshold
        table = summary(direction, anisotropy, measured, k)

        child = dataset.create_child_dataset()
        name = f'Angle to {axis.upper()} (degrees)'
        child.set_scalars(name, angle)
        child.active_name = name
        for i, a in enumerate(AXES):
            child.set_scalars(f'Direction {a.upper()}',
                              np.asfortranarray(direction[i]))
        child.set_scalars('Anisotropy', anisotropy)
        self.progress.value = 100
        return {
            'orientation': child,
            'orientation_tensor': tomviz.utils.make_spreadsheet(COLUMNS,
                                                                table),
        }
