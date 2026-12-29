# -*- coding: utf-8 -*-

###############################################################################
# This source file is part of the Tomviz project, https://tomviz.org/.
# It is released under the 3-Clause BSD License, see "LICENSE".
###############################################################################

"""Cleaning up ultrasonic scans: the math of the Ultrasound operators.

A scan is an array (x, y, depth): a waveform into the part at each position,
as the .nde reader opens it. Instruments store waveforms either rectified
(only the size of the echo) or signed. An echo in signed data is several
swings, so echoes are found on the envelope; what is written back keeps its
sign. A gate is a range of slices along the depth, as in inspection
software. Only NumPy and SciPy are used.
"""

import numpy as np
import scipy.ndimage
import scipy.signal

# Positions along x worked on at a time, to bound the extra memory
_BLOCK = 32
# A depth or brightness step must stand out this much to count as a seam
_MIN_SEAM_SCORE = 20.0
# The spread between lines is taken as at least this: slices, log brightness
_SMALLEST_STEPS = (0.1, 0.01)


def check_scan(a: np.ndarray | None) -> None:
    if a is None:
        raise ValueError('There is no data')
    if a.ndim != 3 or a.shape[2] < 4:
        raise ValueError('Expected a scan with the depth along Z')


def gate_slice(depth: int, first: int, last: int) -> slice:
    """The slices from first to last, both included; last 0 is the end."""
    last = last or depth - 1
    if not 0 <= first < last < depth:
        raise ValueError(f'The gate, slices {first} to {last}, does not fit '
                         f'a scan of {depth} slices')
    return slice(first, last + 1)


def envelope(a: np.ndarray) -> np.ndarray:
    """The size of the echo: the data if rectified, otherwise the envelope
    of the signed waveforms."""
    if a.min() >= 0:
        return a
    out = np.empty(a.shape, np.float32)
    for i in range(0, a.shape[0], _BLOCK):
        block = a[i:i + _BLOCK].astype(np.float32)
        out[i:i + _BLOCK] = np.abs(scipy.signal.hilbert(block, axis=2))
    return out


def _peaks(size: np.ndarray, gate: slice) -> np.ndarray:
    return size[:, :, gate].max(axis=2).astype(np.float32)


def _typical(peaks: np.ndarray) -> float:
    """The median peak of the positions that have any signal."""
    signal = peaks[peaks > 0]
    if signal.size == 0:
        raise ValueError('There is no signal in the gate')
    return float(np.median(signal))


def lost_contact(a: np.ndarray, gate: slice,
                 min_fraction: float = 0.2) -> np.ndarray:
    """The positions, (x, y), whose strongest echo in the gate is below a
    fraction of the scan's median one."""
    peaks = _peaks(envelope(a), gate)
    return peaks < min_fraction * _typical(peaks)


def find_surface(size: np.ndarray, gate: slice, min_fraction: float = 0.2,
                 ) -> tuple[np.ndarray, np.ndarray]:
    """The slice, with decimals, where the echo in the gate begins at each
    position, and where it was really found. It begins where it first
    reaches half its height, which clipped (saturated) peaks do not move.
    Weak echoes, and picks far from those around them, are not trusted:
    those positions take the value of the nearest trusted ones."""
    peaks = _peaks(size, gate)
    window = size[:, :, gate]
    half = peaks / 2
    after = np.argmax(window >= half[:, :, None], axis=2)
    before = np.maximum(after - 1, 0)
    high = np.take_along_axis(window, after[:, :, None], 2)[:, :, 0]
    low = np.take_along_axis(window, before[:, :, None], 2)[:, :, 0]
    rise = high.astype(np.float32) - low
    part = np.divide(high - half, rise, out=np.zeros_like(half),
                     where=rise > 0)
    start = (gate.start + after - part).astype(np.float32)

    # A median keeps the steps between passes; a wide one along x follows
    # the surface over small flaws.
    around = scipy.ndimage.median_filter(start, size=(9, 5), mode='nearest')
    off = np.abs(start - around)
    strong = peaks >= min_fraction * _typical(peaks)
    spread = 1.4826 * float(np.median(off[strong]))
    found = strong & (off <= max(3.0, 5 * spread))
    if not found.any():
        raise ValueError('No surface echo was found in the gate')
    if not found.all():
        nearest = scipy.ndimage.distance_transform_edt(
            ~found, return_distances=False, return_indices=True)
        trusted = np.where(found, start, 0)[tuple(nearest)]
        start = np.where(found, start, trusted)
    return start, found


def shift_waveforms(a: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Move each waveform down by shift, (x, y), whole slices. The values
    are not interpolated; what moves in from outside the scan is 0."""
    out = np.zeros_like(a, order='F')
    depth = np.arange(a.shape[2])
    for i in range(0, a.shape[0], _BLOCK):
        source = depth - shift[i:i + _BLOCK, :, None]
        inside = (source >= 0) & (source < a.shape[2])
        values = np.take_along_axis(a[i:i + _BLOCK],
                                    np.clip(source, 0, a.shape[2] - 1), 2)
        out[i:i + _BLOCK] = np.where(inside, values, 0)
    return out


def level_surface(a: np.ndarray, gate: slice, min_fraction: float = 0.2,
                  blank: bool = False) -> tuple[np.ndarray, int, np.ndarray]:
    """Line up the waveforms on the echo in the gate. Returns the scan, the
    slice the echo now begins at, and where the echo was found."""
    surface, found = find_surface(envelope(a), gate, min_fraction)
    target = int(round(float(np.median(surface[found]))))
    out = shift_waveforms(a, target - np.rint(surface).astype(int))
    if blank:
        out[~found] = 0
    return out, target, found


def _line_steps(surface: np.ndarray, peaks: np.ndarray,
                found: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The typical size of the step in depth and in log brightness from
    each line (second axis) to the next."""
    both = found[:, 1:] & found[:, :-1]
    log = np.log(np.where(found, peaks, 1))
    steps = []
    for values in (surface, log):
        diff = np.ma.masked_array(np.abs(np.diff(values, axis=1)), ~both)
        steps.append(np.ma.median(diff, axis=0).filled(0))
    return steps[0], steps[1]


def find_passes(surface: np.ndarray, peaks: np.ndarray,
                found: np.ndarray) -> list[int]:
    """The first line of each pass after the first: evenly spaced lines
    where the depth or the brightness steps. Empty if none stand out."""
    n = surface.shape[1]
    score = np.zeros(n - 1)
    for step, smallest in zip(_line_steps(surface, peaks, found),
                              _SMALLEST_STEPS):
        # Against the lines around it: a slope is not a seam
        step = step - scipy.ndimage.median_filter(step, 9, mode='nearest')
        spread = max(1.4826 * np.median(np.abs(step)), smallest)
        # Limited, so that one ragged line does not decide
        score += np.clip(step / spread, 0, 20)
    best, seams = _MIN_SEAM_SCORE, []
    for width in range(8, n // 2 + 1):
        for start in range(width):
            at = np.arange(start, n - 1, width)
            # Every seam must show, so the weakest ones decide
            value = np.percentile(score[at], 25) * np.sqrt(len(at))
            if len(at) >= 2 and value > best:
                best, seams = value, [int(s) + 1 for s in at]
    return seams


def _pass_steps(values: np.ndarray, found: np.ndarray,
                edges: list[int]) -> np.ndarray:
    """How much each pass after the first lies above the one before it.

    The step at a seam is not enough: a probe reads a little differently
    from one end to the other, the same in every pass, so each seam jumps
    back by that change. Added up, those jumps would grow from pass to
    pass. The part of the change within the passes that the seams undo is
    therefore the probe's; a change that goes on across them is the
    part's own slope."""
    def change(before: slice, after: slice) -> float:
        both = found[:, before].all(axis=1) & found[:, after].all(axis=1)
        if not both.any():
            return np.nan
        return float(np.median(values[both, after].mean(axis=1) -
                               values[both, before].mean(axis=1)))

    # The first and the last 3 lines of each pass
    ends = [(slice(first, min(first + 3, last)), slice(max(last - 3, first),
                                                       last))
            for first, last in zip(edges, edges[1:])]
    steps = np.array([change(left[1], right[0])
                      for left, right in zip(ends, ends[1:])])
    within = np.array([change(*end) for end in ends])
    if np.isfinite(steps).any() and np.isfinite(within).any():
        probe = float(np.nanmedian(within))
        steps += np.clip(-np.nanmedian(steps), min(probe, 0), max(probe, 0))
    return np.nan_to_num(steps)


def match_passes(a: np.ndarray, gate: slice, width: int = 0,
                 first_width: int = 0, match_depth: bool = True,
                 match_brightness: bool = True
                 ) -> tuple[np.ndarray, list[int], np.ndarray, np.ndarray]:
    """Even out the steps between neighboring passes of the probe, each a
    strip of lines along y, measured on the echo in the gate, which must be
    there in all of the scan. Slopes within the passes stay. Returns the
    scan, the first line of each later pass, and each pass's shift (slices)
    and gain. width 0 finds the passes."""
    size = envelope(a)
    surface, found = find_surface(size, gate)
    peaks = _peaks(size, gate)
    n = a.shape[1]
    if width:
        seams = list(range(first_width or width, n, width))
    else:
        seams = find_passes(surface, peaks, found)
    log = np.log(np.where(found, peaks, 1))
    edges = [0, *seams, n]
    depths, brightness = (
        np.cumsum([0.0, *_pass_steps(values, found, edges)])
        for values in (surface, log))
    shifts = np.zeros(len(depths), int)
    gains = np.ones(len(depths), np.float32)
    if match_depth:
        shifts = (np.rint(np.median(depths)) - np.rint(depths)).astype(int)
    if match_brightness:
        gains = np.exp(np.median(brightness) - brightness
                       ).astype(np.float32)
    lines = np.repeat(np.arange(len(depths)), np.diff(edges))
    out = shift_waveforms(a, np.broadcast_to(shifts[lines], a.shape[:2]))
    if match_brightness:
        out = out.astype(np.float32) * gains[lines][None, :, None]
    return out, seams, shifts, gains


def _echo_starts(window: np.ndarray, echo: str,
                 threshold: float) -> np.ndarray:
    """Where the strongest echo, or the first to reach the threshold, rises
    through half its height: the rule find_surface uses."""
    index = np.arange(window.shape[2])
    if echo == 'first':
        above = window >= threshold
        start = np.argmax(above, axis=2)[:, :, None]
        ended = ~above & (index > start)
        end = np.where(ended.any(axis=2), np.argmax(ended, axis=2),
                       len(index))[:, :, None]
        window = np.where(index < end, window, 0)
    at = np.argmax(window, axis=2)[:, :, None]
    half = np.take_along_axis(window, at, 2) / 2
    # The last slice below half its height before the peak, or -1
    low = np.where((index < at) & (window < half), index, -1).max(
        axis=2, keepdims=True)
    before = np.take_along_axis(window, np.maximum(low, 0), 2)
    after = np.take_along_axis(window, low + 1, 2)
    rise = after.astype(np.float32) - before
    part = np.divide(half - before, rise, out=np.zeros(low.shape),
                     where=(low >= 0) & (rise > 0))
    return (np.maximum(low, 0) + part)[:, :, 0]


def gate_map(a: np.ndarray, gate: slice, echo: str = 'strongest',
             threshold: float = 0.0, zero_slice: float = 0.0,
             slice_step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """The size of the strongest echo in the gate at each position, and the
    depth, below zero_slice, where the strongest echo, or the first to
    reach the threshold, begins. Both are 0 where nothing reaches the
    threshold."""
    if echo not in ('strongest', 'first'):
        raise ValueError(f'Unknown echo: {echo}')
    if echo == 'first' and not threshold > 0:
        raise ValueError('The first echo needs a threshold above 0')
    window = envelope(a)[:, :, gate]
    peaks = window.max(axis=2).astype(np.float32)
    start = np.empty(peaks.shape, np.float32)
    for i in range(0, len(start), _BLOCK):
        start[i:i + _BLOCK] = _echo_starts(window[i:i + _BLOCK], echo,
                                           threshold)
    depth = (gate.start + start - zero_slice) * np.float32(slice_step)
    none = (peaks < threshold) | (peaks <= 0)
    peaks[none] = 0
    depth[none] = 0
    return peaks, depth


def cut_off(a: np.ndarray, gate: slice, threshold: float = 0.0
            ) -> np.ndarray:
    """The positions, (x, y), whose strongest echo in the gate is still
    clearly growing, by a tenth or more, where the gate ends: its real peak
    is deeper."""
    if gate.stop >= a.shape[2]:
        return np.zeros(a.shape[:2], bool)
    size = envelope(a)
    peaks, last = _peaks(size, gate), size[:, :, gate.stop - 1]
    return ((last >= peaks) & (size[:, :, gate.stop] >= 1.1 * last) &
            (peaks >= threshold) & (peaks > 0))


def depth_gain(a: np.ndarray, db_per_length: float, first: int = 0,
               max_db: float = 40.0, slice_step: float = 1.0) -> np.ndarray:
    """Amplify by db_per_length for each unit of depth below slice first,
    up to max_db."""
    if not 0 <= first < a.shape[2]:
        raise ValueError(f'Slice {first} is not in the scan')
    below = np.maximum(np.arange(a.shape[2]) - first, 0) * slice_step
    gain = 10 ** (np.minimum(below * db_per_length, max_db) / 20)
    return a.astype(np.float32) * gain.astype(np.float32)


def remove_common_echoes(a: np.ndarray, gate: slice,
                         over: str = 'scan') -> np.ndarray:
    """Subtract, in the gate, the waveform the positions have in common:
    the median over the scan, or over each line along x or y."""
    axes = {'scan': (0, 1), 'x': 0, 'y': 1}
    if over not in axes:
        raise ValueError(f'Unknown choice: {over}')
    out = a.astype(np.float32, order='F')
    window = out[:, :, gate]
    common = np.median(window, axis=axes[over], keepdims=True)
    window -= common
    if a.min() >= 0:
        # The size of an echo is not negative
        np.maximum(window, 0, out=window)
    return out
