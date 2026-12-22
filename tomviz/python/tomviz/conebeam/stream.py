###############################################################################
# This source file is part of the Tomviz project, https://tomviz.org/.
# It is released under the 3-Clause BSD License, see "LICENSE".
###############################################################################
"""FDK for scans larger than memory: projections read from a file, the
volume written to a file, a slab of slices at a time.

For each slab of the volume only the detector rows it projects onto are
read, pre-weighted and filtered (FDK's filter runs along rows, so rows are
independent), and backprojected through a row-cropped copy of the
geometry. Memory use follows the size of a slab, not of the data. A reader
thread fetches the next slab's rows while the current slab is
reconstructed, and a writer thread stores finished slabs, so the disk and
the backprojection work at the same time.

The result equals the in-memory fdk() up to float rounding: the
redundancy and offset-detector weights depend only on the angles and the
detector columns, which a row crop leaves alone.
"""

from collections.abc import Callable
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
import dataclasses
import os
import threading
import time
from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from tomviz.projectors import backproject_cpu
from tomviz.projectors.geometry import ConeGeometry, VolumeGeometry
from tomviz.projectors.webgpu import choose_backprojector, forget_gpu

from .filtering import offset_padding, pad_detector, preweight_and_filter
from .operator_support import available_memory

# Windows opens files in text mode (newline translation) without O_BINARY.
O_BINARY = getattr(os, 'O_BINARY', 0)
_seek_lock = threading.Lock()


def read_at(fd: int, view: memoryview, offset: int) -> None:
    """Fill view (a writable byte memoryview) from the file at offset.
    Positioned reads release the GIL and leave the file position alone,
    so threads can share a file: os.preadv (Linux, BSD), else os.pread
    (other Unix, macOS), else a seek and read under a lock (Windows).
    Partial reads are continued; only the end of the file stops it."""
    done, size = 0, len(view)
    while done < size:
        if hasattr(os, 'preadv'):
            got = os.preadv(fd, [view[done:]], offset + done)
        else:
            if hasattr(os, 'pread'):
                data = os.pread(fd, size - done, offset + done)
            else:
                with _seek_lock:
                    os.lseek(fd, offset + done, os.SEEK_SET)
                    data = os.read(fd, size - done)
            got = len(data)
            view[done:done + got] = data
        if got == 0:
            raise OSError(f'unexpected end of file at byte {offset + done}')
        done += got


def write_at(fd: int, view: memoryview, offset: int) -> None:
    """Write view (a byte memoryview) to the file at offset, as read_at:
    os.pwrite where it exists (Unix), else a seek and write under a lock."""
    done = 0
    while done < len(view):
        if hasattr(os, 'pwrite'):
            wrote = os.pwrite(fd, view[done:], offset + done)
        else:
            with _seek_lock:
                os.lseek(fd, offset + done, os.SEEK_SET)
                wrote = os.write(fd, view[done:])
        if wrote == 0:
            raise OSError(f'nothing written at byte {offset + done}')
        done += wrote


class RawStack:
    """A C-ordered array in a file, read and written with positioned I/O
    (which releases the GIL, so reads and writes overlap the
    reconstruction). offset: header bytes to skip, as in .npy files.
    transpose: axes to apply to each slab before it is written, for files
    that store a volume's slices in another order of rows and columns
    (the slice axis must stay first)."""

    def __init__(self, path: str, shape: tuple[int, ...],
                 dtype: DTypeLike = np.float32, offset: int = 0,
                 mode: str = 'r',
                 transpose: tuple[int, int, int] | None = None) -> None:
        self.path = path
        self.shape = tuple(int(n) for n in shape)
        self.dtype = np.dtype(dtype)
        self.offset = int(offset)
        if transpose is not None and transpose[0] != 0:
            raise ValueError('Only rows and columns can be reordered')
        self.transpose = transpose
        flags = {'r': os.O_RDONLY, 'r+': os.O_RDWR,
                 'w': os.O_RDWR | os.O_CREAT}[mode]
        self.fd = os.open(path, flags | O_BINARY, 0o644)
        if mode == 'w':
            os.ftruncate(self.fd, self.offset + int(np.prod(self.shape)) *
                         self.dtype.itemsize)

    @classmethod
    def npy(cls, path: str, mode: str = 'r') -> 'RawStack':
        """Open an existing .npy file (C order) without loading it."""
        arr = np.load(path, mmap_mode='r')
        if not arr.flags.c_contiguous:
            raise ValueError(f'{path}: needs a C-ordered array')
        return cls(path, arr.shape, arr.dtype, arr.offset, mode)

    def close(self) -> None:
        os.close(self.fd)

    def read_rows(self, r0: int, r1: int) -> np.ndarray:
        """All frames, rows r0..r1: an (n, r1 - r0, n_u) array."""
        n, n_v, n_u = self.shape
        if not 0 <= r0 < r1 <= n_v:
            raise ValueError(f'Rows {r0} to {r1} of {n_v}')
        out = np.empty((n, r1 - r0, n_u), dtype=self.dtype)
        for k in range(n):
            start = self.offset + (k * n_v + r0) * n_u * self.dtype.itemsize
            try:
                read_at(self.fd, memoryview(out[k]).cast('B'), start)
            except OSError as e:
                raise OSError(f'{self.path}: {e}') from e
        return out

    def write_slab(self, z0: int, data: np.ndarray) -> None:
        """data (nz, ny, nx) at slices z0.. of the volume."""
        if self.transpose is not None:
            data = np.transpose(data, self.transpose)
        data = np.ascontiguousarray(data, dtype=self.dtype)
        start = self.offset + z0 * data[0].size * self.dtype.itemsize
        write_at(self.fd, memoryview(data).cast('B'), start)


def crop_rows(geom: ConeGeometry, r0: int, r1: int) -> ConeGeometry:
    """The geometry of detector rows r0..r1 only: the same source and
    pixel steps, the detector center moved to the middle of those rows."""
    shift = (r0 + (r1 - r0 - 1) / 2) - (geom.n_v - 1) / 2
    return dataclasses.replace(geom, det_center=geom.det_center +
                               shift * geom.det_v, n_v=r1 - r0)


def slab_geometry(vol_geom: VolumeGeometry, z0: int,
                  z1: int) -> VolumeGeometry:
    """The volume slices z0..z1 as a volume of their own."""
    z = vol_geom.z_coords()
    _, cy, cx = vol_geom.center
    return VolumeGeometry((z1 - z0, vol_geom.shape[1], vol_geom.shape[2]),
                          vol_geom.voxel_size,
                          center=(float(z[z0:z1].mean()), cy, cx))


def _plane_rows(geom: ConeGeometry, vol_geom: VolumeGeometry,
                margin: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """For each boundary between slices (nz + 1 of them), the lowest and
    highest detector row it projects onto over all projections, as
    floats with a margin for interpolation. The rows of slices z0..z1 are
    those of boundaries z0 to z1: the corners of a slab are corners of its
    end planes, and a projection's rows are extreme at corners."""
    P = geom.projection_matrices()
    nz = vol_geom.shape[0]
    backproject_cpu.check_in_front_of_source(P, vol_geom.slab_corners(0, nz))
    low, high = np.empty(nz + 1), np.empty(nz + 1)
    step = max(1, (1 << 22) // (4 * len(P)))
    for k0 in range(0, nz + 1, step):
        k1 = min(nz + 1, k0 + step)
        corners = np.concatenate([vol_geom.slab_corners(k, k)[:4]
                                  for k in range(k0, k1)])
        h = np.einsum('kij,cj->kci', P, np.concatenate(
            [corners, np.ones((len(corners), 1))], axis=1))
        v = (h[:, :, 1] / h[:, :, 2]).reshape(len(P), k1 - k0, 4)
        low[k0:k1] = v.min(axis=(0, 2)) - margin
        high[k0:k1] = v.max(axis=(0, 2)) + margin
    return low, high


def _window(low: float, high: float, n_v: int) -> tuple[int, int]:
    """Detector rows r0..r1 from a range of rows; always a window inside
    the detector, even for slices that project off it (they then
    backproject nothing, as in memory)."""
    r0 = int(np.clip(np.floor(low), 0, n_v - 1))
    r1 = int(np.clip(np.ceil(high) + 1, r0 + 1, n_v))
    return r0, r1


def default_memory_bytes() -> int:
    """Half the memory available now, or 4 GiB when that is unknown.
    The rows a slab needs are the costly part: with a cone beam even one
    slice near the top or bottom of the volume projects onto a tall band
    of detector rows, so a small budget forces thin slabs, and the cost
    of each slab then dominates."""
    available = available_memory()
    return available // 2 if available else 4 << 30


def slab_bytes(n_angles: int, rows: int, n_u: int, slices: int, ny: int,
               nx: int) -> int:
    """The memory a slab needs: three sets of its detector rows (the slab
    being backprojected, the next one being filtered, and new rows read
    ahead) and three of its slices (the result, a GPU's read-back copy,
    and the previous slab being written), all float32."""
    return 4 * (3 * n_angles * rows * n_u + 3 * slices * ny * nx)


def plan_slabs(geom: ConeGeometry, vol_geom: VolumeGeometry,
               memory_bytes: int, n_u: int | None = None,
               log: Callable[[str], None] | None = None
               ) -> list[tuple[int, int, int, int]]:
    """Slabs (z0, z1, r0, r1), each as thick as fits in memory_bytes
    (approximately: library overheads come on top). n_u: the width of the
    filtered rows, wider than the detector when it is padded. A slice
    that does not fit on its own still makes a slab, and log says how
    much memory it needs."""
    nz, ny, nx = vol_geom.shape
    n, n_u = geom.n_angles, n_u or geom.n_u
    low, high = _plane_rows(geom, vol_geom)

    def need(z0: int, z1: int) -> int:
        r0, r1 = _window(low[z0:z1 + 1].min(), high[z0:z1 + 1].max(),
                         geom.n_v)
        return slab_bytes(n, r1 - r0, n_u, z1 - z0, ny, nx)

    slabs, worst = [], 0
    z0 = 0
    while z0 < nz:
        z1 = z0 + 1
        while z1 < nz and need(z0, z1 + 1) <= memory_bytes:
            z1 += 1
        if need(z0, z1) > memory_bytes:
            worst = max(worst, need(z0, z1))
        slabs.append((z0, z1) + _window(low[z0:z1 + 1].min(),
                                        high[z0:z1 + 1].max(), geom.n_v))
        z0 = z1
    if worst and log is not None:
        log(f'Warning: some single slices need up to {worst / 2**30:.1f} '
            f'GiB, more than the {memory_bytes / 2**30:.1f} GiB of working '
            'memory')
    return slabs


def new_pieces(window: tuple[int, int],
               previous: tuple[int, int] | None) -> list[tuple[int, int]]:
    """Row ranges of window (r0, r1) not in previous (p0, p1): at most two
    pieces, below and above the overlap."""
    r0, r1 = window
    if previous is None:
        return [(r0, r1)]
    p0, p1 = previous
    lo, hi = max(r0, p0), min(r1, p1)
    if lo >= hi:
        return [(r0, r1)]
    return [(a, b) for a, b in ((r0, lo), (hi, r1)) if b > a]


class _Filterer:
    """The reading and filtering stages of fdk_stream: for slab i, the
    rows new to it read (in a reader thread, a slab ahead) and filtered,
    plus the filtered rows it shares with slab i - 1. Stops early when
    halt is set."""

    def __init__(self, source: RawStack, geom: ConeGeometry,
                 slabs: list[tuple[int, int, int, int]],
                 pad: tuple[int, int], filter_args: tuple,
                 halt: threading.Event, threads: int | None,
                 times: dict[str, float]) -> None:
        self.source, self.geom, self.slabs, self.pad = (source, geom, slabs,
                                                        pad)
        self.filter_args, self.halt, self.threads = (filter_args, halt,
                                                     threads)
        self.times = times
        self.note = None
        windows = [(r0, r1) for _, _, r0, r1 in slabs]
        self.pieces = [new_pieces(w, windows[i - 1] if i else None)
                       for i, w in enumerate(windows)]
        self.reader = ThreadPoolExecutor(1)
        self.reads = {0: self.reader.submit(self.read, 0)}
        self.kept = None  # the last filtered slab (r0, r1, rows)

    def read(self, i: int) -> list[np.ndarray] | None:
        rows = []
        for a, b in self.pieces[i]:
            if self.halt.is_set():
                return None
            rows.append(self.source.read_rows(a, b))
        return rows

    def filter_slab(self, i: int) -> np.ndarray | None:
        if i + 1 < len(self.slabs) and not self.halt.is_set():
            self.reads[i + 1] = self.reader.submit(self.read, i + 1)
        a = time.perf_counter()
        raw = self.reads.pop(i).result()
        b = time.perf_counter()
        if raw is None:
            return None
        _, _, r0, r1 = self.slabs[i]
        width = self.geom.n_u + sum(self.pad)
        filtered = np.empty((self.geom.n_angles, r1 - r0, width),
                            dtype=np.float32)
        for (p0, p1), rows in zip(self.pieces[i], raw):
            done, self.note = preweight_and_filter(
                rows.astype(np.float32, copy=False),
                crop_rows(self.geom, p0, p1), *self.filter_args,
                out=filtered[:, p0 - r0:p1 - r0], pad=self.pad,
                should_stop=self.halt.is_set, threads=self.threads)
            if done is None:
                return None
            self.times['rows'] += p1 - p0
        if self.kept is not None:
            k0, k1, rows = self.kept
            lo, hi = max(r0, k0), min(r1, k1)
            if lo < hi:
                filtered[:, lo - r0:hi - r0] = rows[:, lo - k0:hi - k0]
        self.kept = (r0, r1, filtered)
        self.times['read'] += b - a
        self.times['filter'] += time.perf_counter() - b
        return filtered

    def close(self) -> None:
        self.halt.set()
        self.reader.shutdown(wait=True, cancel_futures=True)


def _backproject_by_columns(filtered: np.ndarray, geom: ConeGeometry,
                            vol_geom: VolumeGeometry, threads: int,
                            progress: Callable[[float, float], None],
                            should_stop: Callable[[], bool]
                            ) -> np.ndarray | None:
    """CPU backprojection of a slab thinner than the thread count, which
    the CPU code would give only one thread per slice: the slab is cut
    across y into one part per thread instead. Progress and cancel stay
    on the calling thread."""
    nz, ny, nx = vol_geom.shape
    y = vol_geom.y_coords()
    bounds = np.linspace(0, ny, min(threads, ny) + 1).astype(int)
    halt = threading.Event()
    done = np.zeros(len(bounds) - 1)

    def part(k: int) -> np.ndarray | None:
        y0, y1 = bounds[k], bounds[k + 1]
        cz, _, cx = vol_geom.center
        sub = VolumeGeometry((nz, y1 - y0, nx), vol_geom.voxel_size,
                             center=(cz, float(y[y0:y1].mean()), cx))
        return backproject_cpu.backproject(
            filtered, geom, sub, threads=1,
            progress=lambda d, t: done.__setitem__(k, d / t),
            should_stop=halt.is_set)

    with ThreadPoolExecutor(len(done)) as pool:
        futures = [pool.submit(part, k) for k in range(len(done))]
        try:
            pending = futures
            while pending:
                finished, pending = wait(pending, 0.2, FIRST_EXCEPTION)
                if any(f.exception() for f in finished):
                    break
                if should_stop():
                    halt.set()
                progress(done.mean() * nz, nz)
        finally:
            halt.set()  # no effect once all are done; else stops the rest
        parts = [f.result() for f in futures]  # raises a part's error
    if any(p is None for p in parts):
        return None
    return np.concatenate(parts, axis=1)


def _backproject(backproject: Callable, filtered: np.ndarray,
                 geom: ConeGeometry, vol_geom: VolumeGeometry, slab: str,
                 threads: int | None, **kwargs: Any) -> np.ndarray | None:
    """backproject(...), with a GPU's failure turned into a RuntimeError
    that says to run again: going on on the CPU could take days."""
    if backproject is backproject_cpu.backproject:
        threads = threads or backproject_cpu.default_threads()
        if vol_geom.shape[0] < threads and vol_geom.shape[1] > 1:
            return _backproject_by_columns(filtered, geom, vol_geom,
                                           threads, **kwargs)
        return backproject(filtered, geom, vol_geom, threads=threads,
                           **kwargs)
    try:
        return backproject(filtered, geom, vol_geom, threads=threads,
                           **kwargs)
    except Exception as e:
        forget_gpu()
        raise RuntimeError(f'The GPU failed on slab {slab} ({e}). Run '
                           'again, or choose the CPU') from e


def fdk_stream(source: RawStack, geom: ConeGeometry,
               vol_geom: VolumeGeometry, target: RawStack,
               filter_name: str = 'ram-lak', cutoff: float = 1.0,
               short_scan: bool | str = 'auto', backend: str = 'auto',
               memory_bytes: int | None = None, threads: int | None = None,
               progress: Callable[[float], None] | None = None,
               should_stop: Callable[[], bool] | None = None,
               log: Callable[[str], None] | None = None
               ) -> dict[str, float] | None:
    """FDK, as fdk(), from source (an object with read_rows(r0, r1) and
    shape (n_angles, n_v, n_u), holding line integrals) into target (an
    object with write_slab(z0, slab) and shape vol_geom.shape), a slab at
    a time within memory_bytes (default: half the memory available now).

    Neighboring slabs need overlapping detector rows. Filtering works row
    by row, so the previous slab's filtered rows are kept and each slab
    reads and filters only the rows new to it. Four stages run at once: a
    reader thread fetches rows a slab ahead, a filter thread prepares the
    next slab, the current one is backprojected, and a writer thread
    stores the previous one. progress, should_stop and log are called on
    the calling thread only.

    If the GPU fails part way, this stops with a RuntimeError rather than
    going on on the CPU, which for a volume this size could take days.

    Returns None when should_stop() said True, else the seconds spent
    reading, filtering, backprojecting, writing and in all, the number of
    slabs, and the detector rows read and filtered."""
    log = log or (lambda msg: None)
    stop = should_stop or (lambda: False)
    if tuple(source.shape) != (geom.n_angles, geom.n_v, geom.n_u):
        raise ValueError(f'Projections of shape {tuple(source.shape)} do '
                         'not match the geometry')
    if tuple(target.shape) != tuple(vol_geom.shape):
        raise ValueError('The output does not match the volume')
    backproject, where = choose_backprojector(backend)
    # Depends only on the columns, so it holds for every row crop
    pad = offset_padding(geom, short_scan)
    slabs = plan_slabs(geom, vol_geom, memory_bytes or
                       default_memory_bytes(), geom.n_u + sum(pad), log)
    log(f'{len(slabs)} slabs; backprojection on {where}')
    t = dict(read=0.0, filter=0.0, backproject=0.0, write=0.0, total=0.0,
             slabs=len(slabs), rows=0)

    start = time.perf_counter()
    halt = threading.Event()
    filterer = _Filterer(source, geom, slabs, pad,
                         (filter_name, cutoff, short_scan), halt, threads, t)
    filter_thread = ThreadPoolExecutor(1)
    writer = ThreadPoolExecutor(1)
    writes = [writer.submit(lambda: None)]
    try:
        next_filtered = filter_thread.submit(filterer.filter_slab, 0)
        for i, (z0, z1, r0, r1) in enumerate(slabs):
            filtered = next_filtered.result()
            if filtered is None or stop():
                writes.pop().result()  # a failed write still counts
                return None
            if i == 0:
                log(f'Redundancy weights: {filterer.note}')
            if i + 1 < len(slabs):
                next_filtered = filter_thread.submit(filterer.filter_slab,
                                                     i + 1)

            def slab_progress(done: float, total: float, i: int = i) -> None:
                if progress is not None:
                    progress((i + done / max(total, 1)) / len(slabs))

            # Progress and cancel within the slab too: slabs can hold
            # hundreds of slices and take minutes.
            a = time.perf_counter()
            vol = _backproject(
                backproject, filtered,
                pad_detector(crop_rows(geom, r0, r1), *pad),
                slab_geometry(vol_geom, z0, z1), f'{i + 1} of {len(slabs)}',
                threads, progress=slab_progress, should_stop=stop)
            t['backproject'] += time.perf_counter() - a
            del filtered
            if vol is None:
                writes.pop().result()
                return None
            a = time.perf_counter()
            writes.pop().result()
            t['write'] += time.perf_counter() - a
            writes.append(writer.submit(target.write_slab, z0, vol))
        a = time.perf_counter()
        writes.pop().result()
        t['write'] += time.perf_counter() - a
    finally:
        halt.set()
        for pool in (filter_thread, writer):
            pool.shutdown(wait=True, cancel_futures=True)
        filterer.close()
    t['total'] = time.perf_counter() - start
    return t
