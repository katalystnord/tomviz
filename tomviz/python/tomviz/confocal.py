# -*- coding: utf-8 -*-

###############################################################################
# This source file is part of the Tomviz project, https://tomviz.org/.
# It is released under the 3-Clause BSD License, see "LICENSE".
###############################################################################

"""Cleaning up confocal scans: the math of the Confocal operators.

A scan is an array (x, y, z) of the light from each voxel, with z along the
axis of the lens, one array per color. Lengths are in micrometers, as the
readers of microscope files give them. Only NumPy and SciPy are used.
"""

from typing import Callable

import numpy as np
import scipy.fft
import scipy.ndimage
import scipy.special

Progress = Callable[[float], None]


def check_scan(a: np.ndarray | None) -> None:
    if a is None:
        raise ValueError('There is no data')
    if a.ndim != 3 or a.shape[2] < 4:
        raise ValueError('Expected a stack of at least 4 slices along Z')


def check_lens(na: float, *indices: float) -> None:
    if not 0 < na < indices[0]:
        raise ValueError(f'The numerical aperture, {na}, must be below the '
                         f'refractive index at the lens, {indices[0]}')
    if min(indices) < 1:
        raise ValueError('A refractive index is at least 1')


# Fading with depth

def slice_signal(a: np.ndarray, percentile: float = 99.0,
                 ) -> tuple[np.ndarray, float]:
    """The signal of each slice, its bright voxels over the background, and
    the background."""
    step = max(1, int(np.sqrt(a.shape[0] * a.shape[1] / 250_000)))
    sample = np.moveaxis(a[::step, ::step], 2, 0).reshape(a.shape[2], -1)
    background = float(np.percentile(sample, 1))
    return np.percentile(sample, percentile, axis=1) - background, background


def fit_fading(signal: np.ndarray, first: int, last: int) -> float:
    """How much the signal fades, as the rate of an exponential per slice,
    from the slices first to last. The line through the logarithms is the
    median of the slopes between pairs, so single odd slices do not count."""
    z = np.arange(first, last + 1)
    z = z[signal[z] > 0]
    if z.size < 4:
        raise ValueError(f'There is too little signal in slices {first} to '
                         f'{last} to measure the fading')
    y = np.log(signal[z])
    i, j = np.triu_indices(z.size, max(1, z.size // 4))
    return -float(np.median((y[j] - y[i]) / (z[j] - z[i])))


def is_even(signal: np.ndarray, first: int, last: int) -> bool:
    """Whether the two halves of the range fade alike, as light that is lost
    in a sample does. A sample that ends dims faster and faster."""
    middle = (first + last) // 2
    if middle - first < 4:
        return True
    halves = [fit_fading(signal, first, middle),
              fit_fading(signal, middle, last)]
    apart = abs(halves[0] - halves[1]) * (last - first)
    return apart < max(0.5, abs(sum(halves)) / 2 * (last - first))


def undo_fading(a: np.ndarray, rate: float, first: int, last: int,
                background: float, max_gain: float) -> np.ndarray:
    """Amplify what is over the background by exp(rate) per slice. Outside
    first to last, where the rate was not measured, the gain stays."""
    z = np.clip(np.arange(a.shape[2]), first, last)
    start = first if rate > 0 else last
    gain = np.minimum(np.exp(rate * (z - start)), max_gain)
    out = np.empty(a.shape, np.float32, order='F')
    for k in range(a.shape[2]):
        out[:, :, k] = (a[:, :, k] - np.float32(background)) * gain[k]
    out += background
    return out


# The depth scale

def depth_factor(depth: np.ndarray, na: float, lens_index: float,
                 sample_index: float, wavelength: float) -> np.ndarray:
    """True depth over the depth the microscope states, at the true depth
    given, both from the cover glass.

    S. V. Loginov, D. B. Boltje et al., Optica 11, 553 (2024), equations 3
    and 13. Near the glass, their measurements agree best with the factor of
    Lyakin et al., which is taken there as they do. (Their equation 19 for it
    is printed as its inverse: 0.653 for the lens they give 1.532 for.)"""
    n1, n2 = lens_index, sample_index
    depth = np.maximum(np.asarray(depth, float), 1e-6)
    if n1 == n2:
        return np.ones_like(depth)
    both = n1 + np.sqrt(n1 ** 2 - na ** 2)
    near = np.sqrt(max(4 * (n2 ** 2 - n1 ** 2) + both ** 2, 0)) / both
    # For n2 < n1 both epsilon and m^2 change sign
    sign = 1 if n2 > n1 else -1
    eps = sign * wavelength / 4 / (n2 * depth)
    spread = eps * (2 - eps)
    root = sign * np.sqrt(np.abs((n2 ** 2 - n1 ** 2) * spread)) / n1
    below = 1 - (n2 / n1) ** 2 * spread
    with np.errstate(divide='ignore', invalid='ignore'):
        deep = np.where((eps < 1) & (below > 0),
                        n2 / n1 * (1 - eps + root) / below, np.inf)
    return np.minimum(deep, near) if sign > 0 else np.maximum(deep, near)


def true_depth(stated: np.ndarray, na: float, lens_index: float,
               sample_index: float, wavelength: float) -> np.ndarray:
    """The true depths of the depths the microscope states."""
    stated = np.asarray(stated, float)
    largest = 2 + 4 * max(stated.max(), 0) * max(sample_index / lens_index, 1)
    true = np.linspace(0, largest, 20001)
    nominal = true / depth_factor(true, na, lens_index, sample_index,
                                  wavelength)
    nominal = np.maximum.accumulate(nominal)
    # Above the glass there is no sample; its slices keep their distances
    return np.where(stated > 0, np.interp(stated, nominal, true), stated)


def resample_depth(a: np.ndarray, depths: np.ndarray,
                   ) -> tuple[np.ndarray, float]:
    """The scan with its slices, which are at the given increasing depths,
    evenly spaced; and that spacing. As many slices as before."""
    n = a.shape[2]
    even = np.linspace(depths[0], depths[-1], n)
    at = np.interp(even, depths, np.arange(n))
    low = np.minimum(at.astype(int), n - 2)
    part = (at - low).astype(np.float32)
    out = np.empty(a.shape, a.dtype, order='F')
    whole = np.issubdtype(a.dtype, np.integer)
    for k in range(n):
        mixed = (a[:, :, low[k]] * (1 - part[k]) +
                 a[:, :, low[k] + 1] * part[k])
        out[:, :, k] = np.rint(mixed) if whole else mixed
    return out, float(even[1] - even[0])


# Sharpening

def blur(shape: tuple[int, int, int], spacing: tuple[float, float, float],
         na: float, index: float, excitation: float, emission: float,
         pinhole: float) -> np.ndarray:
    """How a confocal microscope sees a point: the light that reaches it
    times the light the pinhole lets through from it, centered on [0, 0, 0]
    with the far side wrapped around, and of sum 1.

    The focus of a lens is that of scalar diffraction (Debye), exact in the
    angle; polarization is left out. pinhole is the diameter in Airy units."""
    r = np.hypot(*np.meshgrid(*(np.abs(scipy.fft.fftfreq(n, 1 / n)) * s
                                for n, s in zip(shape[:2], spacing)),
                              indexing='ij'))
    z = np.abs(scipy.fft.fftfreq(shape[2], 1 / shape[2])) * spacing[2]
    levels, back = np.unique(z, return_inverse=True)
    airy = 1.22 * emission / na
    reach = r.max() + pinhole * airy
    fine = min(excitation, emission) / na / 24
    radii = np.arange(0, reach + 2 * fine, fine)

    top = np.arcsin(na / index)
    nodes, weights = np.polynomial.legendre.leggauss(
        int(64 + 2 * index / emission * (levels[-1] + reach)))
    theta = (nodes + 1) * top / 2
    weights = weights * np.sqrt(np.cos(theta)) * np.sin(theta)

    def focus(wavelength: float) -> np.ndarray:
        """(radius, level)"""
        k = 2 * np.pi * index / wavelength
        rings = scipy.special.j0(k * np.outer(radii, np.sin(theta))) * weights
        return np.abs(rings @ np.exp(1j * k * np.outer(np.cos(theta),
                                                       levels))) ** 2

    seen = focus(emission)
    if pinhole > 0:
        # The mean over a disc around each radius
        rho = (np.sqrt((np.arange(12) + 0.5) / 12) * pinhole * airy / 2)
        phi = (np.arange(16) + 0.5) * np.pi / 16
        away = np.sqrt(radii[:, None, None] ** 2 + rho[:, None] ** 2 +
                       2 * radii[:, None, None] * rho[:, None] * np.cos(phi))
        seen = np.stack([np.interp(away, radii, level).mean(axis=(1, 2))
                         for level in seen.T], axis=1)
    both = focus(excitation) * seen
    out = np.stack([np.interp(r, radii, both[:, i])
                    for i in range(levels.size)], axis=2)[:, :, back]
    return (out / out.sum()).astype(np.float32)


def _width(profile: np.ndarray) -> float:
    """Full width at half maximum, in samples, of a centered wrapped one."""
    half = profile[:profile.size // 2 + 1]
    below = np.flatnonzero(half < half[0] / 2)
    if below.size == 0:
        return float(profile.size)
    i = below[0]
    return 2 * float(i - 1 + (half[i - 1] - half[0] / 2) /
                     (half[i - 1] - half[i]))


def blur_widths(shape: tuple[int, int, int],
                spacing: tuple[float, float, float], *lens: float,
                ) -> tuple[float, float]:
    """The full widths at half maximum of the blur across and along z."""
    fine = min(lens[2:4]) / lens[0] / 40
    across = blur((256, 1, 1), (fine, 1, 1), *lens)[:, 0, 0]
    along = blur((1, 1, 1024), (1, 1, fine), *lens)[0, 0]
    return _width(across) * fine, _width(along) * fine


def _bend(a: np.ndarray) -> np.ndarray:
    """The divergence of the direction of the gradient: below zero on specks
    and ridges, above it in dips."""
    steps = [np.diff(a, axis=k, append=a.take([-1], k)) for k in range(3)]
    size = np.sqrt(sum(s * s for s in steps) + (1e-3 * a.max()) ** 2)
    return sum(np.diff(s / size, axis=k, prepend=0)
               for k, s in enumerate(steps))


def sharpen(a: np.ndarray, spacing: tuple[float, float, float],
            lens: tuple[float, float, float, float, float],
            iterations: int, background: float, smoothness: float = 0.0,
            progress: Progress | None = None,
            canceled: Callable[[], bool] = lambda: False) -> np.ndarray:
    """Richardson-Lucy deconvolution: the light that, blurred by the lens,
    most likely gave this scan, for noise that is a count of photons. lens is
    what blur() takes after the spacing. smoothness holds back the grain that
    noise turns into, by total variation (Dey et al. 2006)."""
    # Room for the blur, so that light does not come in from the far side
    across, along = blur_widths(a.shape, spacing, *lens)
    margins = [int(np.ceil(1.5 * w / s)) if n > 1 else 0
               for w, s, n in zip((across, across, along), spacing, a.shape)]
    shape = tuple(scipy.fft.next_fast_len(n + 2 * m, real=True)
                  for n, m in zip(a.shape, margins))
    inside = tuple(slice(m, m + n) for n, m in zip(a.shape, margins))

    def transform(x: np.ndarray) -> np.ndarray:
        return scipy.fft.rfftn(x, workers=-1)

    # Symmetric, so its transform is real, and is its own transpose
    otf = transform(blur(shape, spacing, *lens)).real

    def blurred(x: np.ndarray) -> np.ndarray:
        return scipy.fft.irfftn(transform(x) * otf, shape, workers=-1)

    scan = np.maximum(a.astype(np.float32) - np.float32(background), 0)
    seen = np.zeros(shape, np.float32)
    seen[inside] = 1
    # How much of a voxel's light the scan caught; none is made up outside
    caught = np.maximum(blurred(seen), 1e-2)
    guess = np.full(shape, max(float(scan.mean()), 1e-6), np.float32)
    floor = 1e-6 * max(float(scan.max()), 1e-6)
    for i in range(iterations):
        if canceled():
            break
        ratio = np.zeros(shape, np.float32)
        ratio[inside] = scan / np.maximum(blurred(guess)[inside], floor)
        change = np.maximum(blurred(ratio), 0)
        if smoothness > 0:
            change /= np.maximum(caught - smoothness * _bend(guess), 0.1)
        else:
            change /= caught
        guess *= change
        if progress is not None:
            progress((i + 1) / iterations)
    return np.asfortranarray(guess[inside] + np.float32(background))


# Sharpening without the lens

# How much of the strength each layer of detail gets, finest first. The finest
# is mostly noise.
_LAYERS = (1.0, 3.0, 1.0)


def _smooth(a: np.ndarray, layer: int) -> np.ndarray:
    kernel = np.zeros(4 * 2 ** layer + 1, np.float32)
    kernel[::2 ** layer] = np.array([1, 4, 6, 4, 1]) / 16
    for axis in range(3):
        a = scipy.ndimage.correlate1d(a, kernel, axis, mode='nearest')
    return a


def sharpen_wavelet(a: np.ndarray, strength: float, noise: float,
                    progress: Progress | None = None,
                    canceled: Callable[[], bool] = lambda: False,
                    ) -> np.ndarray:
    """Split the scan into layers of finer and coarser detail (the starlet
    wavelet, Starck et al. 2007), leave out what is below noise times the
    noise of its layer, and amplify the rest."""
    rest = np.asfortranarray(a, np.float32)
    lowest = float(rest.min())
    out = np.zeros_like(rest)
    for layer, share in enumerate(_LAYERS):
        if canceled():
            break
        smoother = _smooth(rest, layer)
        detail = rest - smoother
        rest = smoother
        # Voxels without any light have no noise to measure
        sample = np.abs(detail[::2, ::2, ::2])
        sample = sample[sample > 0]
        if noise > 0 and sample.size:
            limit = noise * float(np.median(sample)) / 0.6745
            detail[np.abs(detail) < limit] = 0
        out += (1 + strength * share) * detail
        if progress is not None:
            progress((layer + 1) / len(_LAYERS))
    out += rest
    return np.maximum(out, lowest, out=out)
