"""Digital volume correlation: the displacement field between a
reference scan and a deformed scan of the same sample, measured by
following cubic subsets of the reference into the deformed scan.

Subsets are centered on a grid every step voxels from the first voxel,
clipped where the volume ends. Each subset is first found to the nearest
voxel, by phase correlation with the same box of the deformed scan
moved by the whole scans' shift (itself from phase correlation of the
binned scans), within a search range of at most half the subset; then
to a fraction of a voxel, by inverse-compositional Gauss-Newton on the
zero-normalized sum of squared differences, with cubic-spline
interpolation of the deformed scan. Both ignore changes of brightness
and contrast between the scans.

A point is left out (NaN) where its subset has too little texture,
where the best match lies on the edge of the search window, where the
refinement does not converge, or where the match is poor.

The result is a volume on the grid: the displacement along x, y and z
and its magnitude, in the units of the voxel spacing, the correlation
coefficient of each match, and two small strains from the
displacement's gradient: the volumetric strain (the trace) and the
equivalent strain (von Mises).
"""

from typing import Callable

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

SUMMARY_COLUMNS = ['Points', 'Measured (%)', 'Mean Displacement X',
                   'Mean Displacement Y', 'Mean Displacement Z',
                   'Median Correlation', 'Global Shift X (voxels)',
                   'Global Shift Y (voxels)', 'Global Shift Z (voxels)']


def global_shift(reference: np.ndarray, deformed: np.ndarray,
                 most: int = 128) -> np.ndarray:
    """The whole voxel shift of deformed from reference, by phase
    correlation of the scans binned to at most most voxels a side."""
    from skimage.registration import phase_cross_correlation

    factor = max(1, int(np.ceil(max(reference.shape) / most)))

    def binned(v: np.ndarray) -> np.ndarray:
        cut = tuple(slice(0, n - n % factor) for n in v.shape)
        v = v[cut].astype(np.float32)
        shape = [n // factor for n in v.shape]
        return v.reshape(shape[0], factor, shape[1], factor, shape[2],
                         factor).mean(axis=(1, 3, 5))

    shift, _, _ = phase_cross_correlation(binned(deformed),
                                          binned(reference),
                                          normalization=None)
    return np.rint(np.asarray(shift) * factor).astype(int)


def _window(center: np.ndarray, half: int, shape: tuple[int, ...]
            ) -> tuple[slice, ...]:
    return tuple(slice(max(c - half, 0), min(c + half + 1, n))
                 for c, n in zip(center, shape))


def match(reference: np.ndarray, deformed: np.ndarray,
          center: np.ndarray, half: int, search: int, shift: np.ndarray,
          min_contrast: float, iterations: int = 30
          ) -> tuple[np.ndarray, float]:
    """The displacement (voxels) of the subset of reference around
    center into deformed, and the zero-normalized correlation of the
    match. NaN where it cannot be measured."""
    from scipy import fft, ndimage

    failed = np.full(3, np.nan), np.nan
    box = _window(center, half, reference.shape)
    f = reference[box].astype(np.float64)
    f = f - f.mean()
    norm_f = np.sqrt(np.sum(f ** 2))
    if norm_f < min_contrast * np.sqrt(f.size) or min(f.shape) < 3:
        return failed
    # Whole voxels: phase correlation with the same box in the deformed
    # scan, moved by the whole scans' shift (filled with its mean where
    # that leaves the volume), both tapered by a Hann window
    start = np.array([b.start for b in box])
    lo = start + shift
    inside = tuple(slice(max(a, 0), min(a + n, m)) for a, n, m in
                   zip(lo, f.shape, deformed.shape))
    if any(b.stop - b.start < 3 for b in inside):
        return failed
    part = deformed[inside].astype(np.float64)
    g = np.full(f.shape, part.mean())
    g[tuple(slice(b.start - a, b.stop - a) for a, b in zip(lo, inside))] = \
        part
    taper = np.ones(f.shape)
    for k, n in enumerate(f.shape):
        taper = taper * np.moveaxis(np.hanning(n + 2)[1:-1][:, None, None],
                                    0, k)
    cross = fft.rfftn((g - g.mean()) * taper, workers=1) * np.conj(
        fft.rfftn(f * taper, workers=1))
    cross /= np.abs(cross) + 1e-12 * np.abs(cross).max()
    surface = fft.irfftn(cross, f.shape, workers=1)
    peak = np.array(np.unravel_index(np.argmax(surface), f.shape))
    # Wrapped: beyond half the subset, the shift is negative
    peak = np.where(peak > np.array(f.shape) // 2, peak - f.shape, peak)
    u = shift + peak
    # On the edge of the search range, a better match may lie beyond
    if np.any(np.abs(peak) >= search):
        return failed

    # A fraction of a voxel: inverse-compositional Gauss-Newton
    grid = np.indices(f.shape).reshape(3, -1).astype(np.float64)
    gradient = np.stack([g.ravel() for g in np.gradient(f)])
    # einsum, not BLAS, whose own threads would multiply ours
    hessian = np.einsum('in,jn->ij', gradient, gradient)
    f_flat = f.ravel()
    margin = 4
    lo = np.maximum(start + np.floor(u).astype(int) - margin, 0)
    hi = np.minimum(start + f.shape + np.ceil(u).astype(int) + margin + 1,
                    deformed.shape)
    region = ndimage.spline_filter(
        deformed[tuple(slice(a, b) for a, b in zip(lo, hi))].astype(
            np.float64), order=3)
    u = u.astype(np.float64)
    for _ in range(iterations):
        where = grid + (start + u - lo)[:, None]
        if np.any(where.min(axis=1) < 0) or \
                np.any(where.max(axis=1) > np.array(region.shape) - 1):
            return failed
        g = ndimage.map_coordinates(region, where, order=3,
                                    prefilter=False)
        g = g - g.mean()
        norm_g = np.sqrt(np.sum(g ** 2))
        if norm_g == 0:
            return failed
        # min over d of |f(x + d) - g(x + u)|^2, f(x + d) ~ f + grad f d;
        # then u composed with the inverse of d
        residual = g * (norm_f / norm_g) - f_flat
        step = np.linalg.solve(hessian, np.einsum('in,n->i', gradient,
                                                  residual))
        u -= step
        if np.abs(step).max() < 1e-4:
            break
    else:
        return failed
    where = grid + (start + u - lo)[:, None]
    g = ndimage.map_coordinates(region, where, order=3, prefilter=False)
    g = g - g.mean()
    correlation = float(f_flat @ g / (norm_f * np.sqrt(np.sum(g ** 2))))
    return u, correlation


def correlate(reference: np.ndarray, deformed: np.ndarray, subset: int,
              step: int, search: int, min_correlation: float,
              threads: int = 8,
              should_stop: Callable[[], bool] | None = None,
              progress: Callable[[float], None] | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The displacement (grid shape + (3,), voxels) and correlation at
    grid points every step voxels from voxel 0, and the global shift.
    None if stopped."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    stop = should_stop or (lambda: False)
    shift = global_shift(reference, deformed)
    shape = tuple((n - 1) // step + 1 for n in reference.shape)
    centers = np.indices(shape).reshape(3, -1).T * step
    # A subset's texture must stand out from a scan's noise: a share of
    # the reference's spread
    min_contrast = 0.02 * float(np.std(reference[::4, ::4, ::4]))
    half = subset // 2
    # Phase correlation wraps around at half the subset
    search = min(search, half)

    def one(center: np.ndarray) -> tuple[np.ndarray, float]:
        if stop():
            return np.full(3, np.nan), np.nan
        return match(reference, deformed, center, half, search, shift,
                     min_contrast)

    results = []
    with ThreadPoolExecutor(min(threads, os.cpu_count() or 1)) as pool:
        for result in pool.map(one, centers):
            results.append(result)
            if progress is not None and len(results) % 64 == 0:
                progress(len(results) / len(centers))
    if stop():
        return None
    displacement = np.array([r[0] for r in results]).reshape(shape + (3,))
    correlation = np.array([r[1] for r in results]).reshape(shape)
    poor = ~(correlation >= min_correlation)
    displacement[poor] = np.nan
    correlation[poor] = np.nan
    return displacement, correlation, shift


def strains(displacement: np.ndarray, spacing: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray]:
    """Volumetric and equivalent (von Mises) small strains of a
    displacement field (grid shape + (3,), physical units) on a grid of
    the given spacing."""
    shape = displacement.shape[:3]
    gradient = np.empty(shape + (3, 3))
    for i in range(3):
        for j in range(3):
            if shape[j] > 1:
                gradient[..., i, j] = np.gradient(displacement[..., i],
                                                  spacing[j], axis=j)
            else:
                gradient[..., i, j] = 0
    strain = 0.5 * (gradient + np.swapaxes(gradient, -1, -2))
    volumetric = np.trace(strain, axis1=-2, axis2=-1)
    deviatoric = strain - volumetric[..., None, None] / 3 * np.eye(3)
    equivalent = np.sqrt(2 / 3 * np.sum(deviatoric ** 2, axis=(-2, -1)))
    return volumetric, equivalent


class DigitalVolumeCorrelation(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, deformed_dataset: Dataset = None,
                  subset_size: int = 32, step: int = 16,
                  search_range: int = 10, min_correlation: float = 0.8
                  ) -> dict | None:
        """The displacement field from this scan to the deformed one."""
        reference = dataset.active_scalars
        if deformed_dataset is None or reference is None:
            raise RuntimeError('Choose the deformed scan')
        deformed = deformed_dataset.active_scalars
        if deformed is None or deformed.shape != reference.shape:
            raise RuntimeError('The deformed scan must have the same shape '
                               'as the reference')
        if reference.ndim != 3:
            raise RuntimeError('The volumes must be 3D')
        if subset_size < 5 or step < 1 or search_range < 1:
            raise RuntimeError('The subset must be at least 5 voxels, the '
                               'step and the search range at least 1')
        spacing = np.array(dataset.spacing if dataset.spacing is not None
                           else (1.0, 1.0, 1.0), dtype=float)
        self.progress.maximum = 100
        self.progress.value = 0
        self.progress.message = 'Correlating subsets'

        def progress(fraction: float) -> None:
            self.progress.value = int(99 * fraction)

        result = correlate(reference, deformed, subset_size, step,
                           search_range, min_correlation,
                           should_stop=lambda: self.canceled,
                           progress=progress)
        if result is None:
            return None
        displacement, correlation, shift = result
        displacement = displacement * spacing
        volumetric, equivalent = strains(displacement, step * spacing)

        child = dataset.create_child_dataset()
        child.spacing = list(step * spacing)
        for k, axis in enumerate('XYZ'):
            child.set_scalars(f'Displacement {axis}',
                              np.asfortranarray(displacement[..., k]))
        magnitude = np.linalg.norm(displacement, axis=-1)
        child.set_scalars('Displacement', np.asfortranarray(magnitude))
        child.set_scalars('Correlation', np.asfortranarray(correlation))
        child.set_scalars('Volumetric Strain',
                          np.asfortranarray(volumetric))
        child.set_scalars('Equivalent Strain',
                          np.asfortranarray(equivalent))
        child.active_name = 'Displacement'
        measured = np.isfinite(correlation)
        with np.errstate(invalid='ignore'):
            summary = np.array([[
                correlation.size, 100 * measured.mean(),
                *(np.nanmean(displacement[..., k]) if measured.any()
                  else np.nan for k in range(3)),
                np.nanmedian(correlation) if measured.any() else np.nan,
                *shift]])
        self.progress.value = 100
        return {
            'displacement': child,
            'correlation_summary': tomviz.utils.make_spreadsheet(
                SUMMARY_COLUMNS, summary),
        }
