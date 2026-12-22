###############################################################################
# This source file is part of the Tomviz project, https://tomviz.org/.
# It is released under the 3-Clause BSD License, see "LICENSE".
###############################################################################
"""Projections read a band of detector rows at a time, for fdk_stream.

A source has .shape (n_projections, n_rows, n_columns) and
read_rows(r0, r1), which returns rows r0..r1 of every projection as an
(n, r1 - r0, n_columns) array. Frames are (rows, columns) as detectors
store them; rows run along the rotation axis.

  FrameFiles      TIFF files, one or many frames each (and any image
                  format Pillow reads, decoded whole)
  LineIntegrals   -ln((I - dark) / (flat - dark)) of another source
"""

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np

from .stream import O_BINARY, read_at


def _tiff_frames(tif: object, path: str
                 ) -> Iterator[tuple[int, object, int | None]]:
    """(page index, page, byte offset of the frame or None) for every frame
    of an open TIFF. ImageJ writes a stack over 4 GB as a single IFD, with
    the frame count in its description and the frames stored one after
    another from the first frame's offset: those are frames of page 0, at
    offsets past it, found without reading the data."""
    pages = tif.pages
    if (tif.is_imagej and len(pages) == 1 and
            int(tif.imagej_metadata.get('images', 1)) > 1):
        page = pages[0]
        start = tif.series[0].dataoffset
        if start is None or len(page.shape) != 2:
            raise ValueError(
                f'{path}: an ImageJ stack of '
                f'{tif.imagej_metadata["images"]} frames in one IFD, which '
                'can only be read as uncompressed grayscale frames')
        step = int(np.prod(page.shape)) * page.dtype.itemsize
        count = int(np.prod(tif.series[0].shape[:-2]))
        for k in range(count):
            yield 0, page, start + k * step
        return
    for i, page in enumerate(pages):
        plain = page.is_memmappable and len(page.shape) == 2
        yield i, page, page.dataoffsets[0] if plain else None


class FrameFiles:
    """Projections in image files, in order: one file per projection or
    multi-page TIFF stacks.

    Uncompressed TIFF pages, which scanners write, are read row band by
    row band with positioned reads at the page's offset in the file, from
    several threads (on an NVMe drive, parallel small reads are much
    faster than one after another). Compressed pages and other formats are
    decoded whole for every band: correct, but slower."""

    def __init__(self, files: Sequence[str | os.PathLike],
                 threads: int = 8) -> None:
        import tifffile
        self.files = [os.fspath(f) for f in files]
        if not self.files:
            raise ValueError('No projection files')
        # (path, byte offset or None, page index, byte order)
        self.frames = []
        shape = dtype = None
        for path in self.files:
            if not path.lower().endswith(('.tif', '.tiff')):
                self.frames.append((path, None, 0, None))
                continue
            with tifffile.TiffFile(path) as tif:
                for i, page, offset in _tiff_frames(tif, path):
                    if shape is None:
                        shape, dtype = tuple(page.shape), page.dtype
                    elif tuple(page.shape) != shape:
                        raise ValueError(
                            f'{path} page {i}: {tuple(page.shape)} pixels, '
                            f'the first frame has {shape}')
                    elif page.dtype != dtype:
                        # Read at its offset as the first frame's dtype,
                        # it would be garbage
                        raise ValueError(
                            f'{path} page {i}: {page.dtype} pixels, the '
                            f'first frame has {np.dtype(dtype)}')
                    self.frames.append((path, offset, i, tif.byteorder))
        if shape is None:  # no TIFF at all: decode the first frame
            first = self._decode(self.frames[0])
            shape, dtype = first.shape, first.dtype
        if len(shape) != 2:
            raise ValueError(f'Expected grayscale frames, got {shape}')
        self.shape = (len(self.frames),) + tuple(shape)
        self.dtype = np.dtype(dtype)
        self.threads = threads

    @staticmethod
    def _decode(frame: tuple) -> np.ndarray:
        path, _, page, _ = frame
        if path.lower().endswith(('.tif', '.tiff')):
            import tifffile
            return tifffile.imread(path, key=page)
        from PIL import Image
        return np.asarray(Image.open(path))

    def _read_frame(self, k: int, r0: int, r1: int,
                    out: np.ndarray) -> None:
        path, offset, _, byteorder = self.frames[k]
        if offset is None:
            out[...] = self._decode(self.frames[k])[r0:r1]
            return
        n_u = self.shape[2]
        file_dtype = self.dtype.newbyteorder(byteorder)
        buf = np.empty((r1 - r0, n_u), dtype=file_dtype)
        fd = os.open(path, os.O_RDONLY | O_BINARY)
        try:
            read_at(fd, memoryview(buf).cast('B'),
                    offset + r0 * n_u * file_dtype.itemsize)
        except OSError as e:
            raise OSError(f'{path}: {e}') from e
        finally:
            os.close(fd)
        out[...] = buf

    def read_rows(self, r0: int, r1: int,
                  views: np.ndarray | None = None) -> np.ndarray:
        """Rows r0..r1 of every frame, or of the frames listed in views."""
        views = range(self.shape[0]) if views is None else views
        out = np.empty((len(views), r1 - r0, self.shape[2]), np.float32)
        with ThreadPoolExecutor(self.threads) as pool:
            for f in [pool.submit(self._read_frame, k, r0, r1, out[j])
                      for j, k in enumerate(views)]:
                f.result()
        return out

    def close(self) -> None:
        pass


def _as_band(value: object, r0: int, r1: int,
             views: np.ndarray | None = None) -> np.ndarray:
    """A scalar, a frame (rows, columns) or per-projection levels (n,)
    cut to rows r0..r1 (and to the projections in views), shaped to
    broadcast over (n, rows, columns)."""
    if value is None:
        return np.float32(0)
    value = np.asarray(value, dtype=np.float32)
    if value.ndim == 0:
        return value
    if value.ndim == 1:
        return (value if views is None else value[views])[:, None, None]
    return value[r0:r1]


class LineIntegrals:
    """-ln((I - dark) / (flat - dark)) of the intensities another source
    reads, computed band by band in the reader thread.

    flat: a frame (rows, columns), one open-beam level for all, or one per
    projection (n,) (see open_beam_levels). dark: a frame or a level.
    As the Flat/Dark Correction operator does: the transmission is clipped
    to min_transmission, and dead pixels (flat <= dark) give no
    attenuation."""

    def __init__(self, source: object, flat: object, dark: object = None,
                 min_transmission: float = 1e-6) -> None:
        self.source = source
        self.shape = source.shape
        self.flat = flat
        self.dark = dark
        self.min_transmission = np.float32(min_transmission)
        gain = np.asarray(flat, np.float32) - np.asarray(
            0 if dark is None else dark, np.float32)
        if gain.ndim == 0 and gain <= 0:
            raise ValueError('The open beam must be brighter than the dark '
                             'level')

    def read_rows(self, r0: int, r1: int,
                  views: np.ndarray | None = None) -> np.ndarray:
        """Rows r0..r1 of every projection, or of those listed in views."""
        # Sources may return integer counts (RawStack keeps the file's
        # dtype): corrected in float32, in place only on a float32 band
        t = np.asarray(self.source.read_rows(r0, r1) if views is None else
                       self.source.read_rows(r0, r1, views),
                       dtype=np.float32)
        dark = _as_band(self.dark, r0, r1, views)
        gain = _as_band(self.flat, r0, r1, views) - dark
        dead = gain <= 0
        gain = np.where(dead, np.float32(1), gain)
        t -= dark
        t /= gain
        np.maximum(t, self.min_transmission, out=t)
        np.log(t, out=t)
        np.negative(t, out=t)
        if np.any(dead):
            t[np.broadcast_to(dead, t.shape)] = 0
        return t

    def close(self) -> None:
        self.source.close()


def open_beam_levels(source: object, percentile: float = 99.5,
                     n_rows: int = 32) -> np.ndarray:
    """One open-beam level per projection, from its brightest pixels;
    from n_rows detector rows spread over the frame instead of every
    pixel, so that estimating it costs a small fraction of one pass over
    the data."""
    n_v = source.shape[1]
    rows = np.unique(np.linspace(0, n_v - 1, min(n_rows, n_v)).astype(int))
    sample = np.concatenate([source.read_rows(r, r + 1) for r in rows],
                            axis=1)
    return np.percentile(sample.reshape(len(sample), -1), percentile,
                         axis=1).astype(np.float32)
