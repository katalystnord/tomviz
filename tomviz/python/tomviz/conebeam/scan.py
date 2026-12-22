###############################################################################
# This source file is part of the Tomviz project, https://tomviz.org/.
# It is released under the 3-Clause BSD License, see "LICENSE".
###############################################################################
"""Opening a scan on disk for streamed reconstruction, without loading it:
a folder of TIFF files, a pattern, a multi-page TIFF, .npy, or raw frames.
These carry no geometry, which comes from parameters."""

from collections.abc import Callable, Sequence
import glob
import os
import re

import numpy as np

from .sources import FrameFiles, LineIntegrals, open_beam_levels
from .stream import RawStack


class Scan:
    """A row source of the projections (intensities or line integrals),
    and a description for messages."""

    def __init__(self, source: object, kind: str) -> None:
        self.source = source
        self.kind = kind

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.source.shape

    def close(self) -> None:
        self.source.close()


def _is_pattern(path: str) -> bool:
    """A glob pattern, not a file: * ? [ in a path that does not exist
    (folders and files may have brackets in their names)."""
    return not os.path.exists(path) and any(c in path for c in '*?[')


def _numeric_order(name: str) -> list:
    """Sort key that compares the numbers in file names by value, so
    proj_2 comes before proj_10 whether or not the numbers are padded."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', name)]


def _tiff_files(path: str) -> list[str]:
    if os.path.isdir(path):
        files = sorted((os.path.join(path, f) for f in os.listdir(path)
                        if f.lower().endswith(('.tif', '.tiff'))),
                       key=_numeric_order)
        if not files:
            raise ValueError(f'{path}: no TIFF files in the folder')
        return files
    if _is_pattern(path):
        files = sorted(glob.glob(path), key=_numeric_order)
        if not files:
            raise ValueError(f'{path}: no files match')
        return files
    return [path]


def open_scan(path: str, raw_shape: Sequence[int] | None = None,
              raw_dtype: str = 'float32', raw_offset: int = 0) -> Scan:
    """A Scan of the projections at path: a folder of TIFF files, a
    pattern such as proj_*.tif, or a (multi-page) TIFF, all in the order
    of the numbers in their names; .npy (C order); or raw C-ordered
    frames of raw_shape (n, rows, columns), after raw_offset bytes."""
    path = os.fspath(path)
    if raw_shape is not None:
        expected = raw_offset + int(np.prod(raw_shape)) * \
            np.dtype(raw_dtype).itemsize
        if os.path.getsize(path) != expected:
            raise ValueError(f'{path} has {os.path.getsize(path)} bytes, '
                             f'not the {expected} of {tuple(raw_shape)} '
                             f'{raw_dtype}')
        return Scan(RawStack(path, raw_shape, raw_dtype, raw_offset),
                    'raw frames')
    low = path.lower()
    if os.path.isdir(path) or low.endswith(('.tif', '.tiff')) or \
            _is_pattern(path):
        return Scan(FrameFiles(_tiff_files(path)), 'TIFF frames')
    if low.endswith('.npy'):
        stack = RawStack.npy(path)
        if len(stack.shape) != 3:
            stack.close()
            raise ValueError(f'{path}: expected (angles, rows, columns), '
                             f'got {stack.shape}')
        return Scan(stack, '.npy stack')
    raise ValueError(f'{path}: give a TIFF folder, pattern or file, a .npy '
                     'file, or the shape of a raw file')


def line_integrals(scan: Scan, mode: str = 'auto', i0: float = 0.0,
                   dark_level: float = 0.0, percentile: float = 99.5,
                   log: Callable[[str], None] | None = None) -> object:
    """The scan's projections as line integrals, -ln((I - dark) / I0).

    mode: 'none' when they already are; 'open-beam' for intensities, with
    the open-beam level I0 given, or else estimated for each projection
    from its brightest pixels; 'auto' takes floating-point data without
    i0 as line integrals, and anything else as intensities."""
    log = log or (lambda msg: None)
    if mode == 'auto':
        floating = np.issubdtype(scan.source.dtype, np.floating)
        mode = 'none' if floating and i0 <= 0 else 'open-beam'
    if mode == 'none':
        log('Projections taken as line integrals')
        return scan.source
    if mode != 'open-beam':
        raise ValueError(f'Unknown intensity mode {mode!r}')
    if i0 > 0:
        log(f'Line integrals with an open-beam level of {i0:g}')
        return LineIntegrals(scan.source, np.float32(i0), dark_level)
    levels = open_beam_levels(scan.source, percentile)
    log(f'Open-beam levels estimated for each projection ({levels.min():g} '
        f'to {levels.max():g})')
    return LineIntegrals(scan.source, levels, dark_level)
