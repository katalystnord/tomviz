###############################################################################
# This source file is part of the Tomviz project, https://tomviz.org/.
# It is released under the 3-Clause BSD License, see "LICENSE".
###############################################################################
"""Reconstruct cone-beam projections on disk into a volume on disk, never
holding all of either in memory (see stream.fdk_stream).

    python -m tomviz.conebeam.reconstruct_file PROJECTIONS OUTPUT.emd

PROJECTIONS is a .npy file of line integrals, (n_angles, rows, columns)
in C order, or a raw file of them with --raw-shape. OUTPUT.emd opens in
Tomviz like any other volume. Run with --help for the options.
"""

import argparse
from collections.abc import Callable, Sequence
import os
import sys
import time

import numpy as np

from tomviz.projectors.geometry import VolumeGeometry

from .operator_support import build_geometry, build_volume
from .stream import RawStack, default_memory_bytes, fdk_stream


def create_emd(path: str, vol_geom: VolumeGeometry,
               name: str = 'FDK') -> RawStack:
    """An EMD file (the HDF5 layout Tomviz opens) for a vol_geom volume in
    mm, with its data set allocated contiguously, returned as a RawStack
    that writes slabs straight into it.

    Tomviz stores a volume with x along the rotation axis (our z), then
    our x and y (see operator_support.set_volume); on disk that is
    (n_z, n_x, n_y) in C order, so a slab of slices is one block of the
    file."""
    import h5py
    nz, ny, nx = vol_geom.shape
    dz, dy, dx = vol_geom.voxel_size
    with h5py.File(path, 'w') as f:
        f.attrs.create('version_major', 0, dtype='uint32')
        f.attrs.create('version_minor', 2, dtype='uint32')
        group = f.create_group('data').create_group('tomography')
        group.attrs.create('emd_group_type', 1, dtype='uint32')
        space = h5py.h5s.create_simple((nz, nx, ny))
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_layout(h5py.h5d.CONTIGUOUS)
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
        h5py.h5d.create(group.id, b'data', h5py.h5t.IEEE_F32LE, space,
                        dcpl=dcpl)
        data = group['data']
        data.attrs['name'] = name
        offset = data.id.get_offset()
        for i, (axis, n, step) in enumerate((('x', nz, dz), ('y', nx, dx),
                                             ('z', ny, dy))):
            d = group.create_dataset(f'dim{i + 1}', data=np.arange(
                n, dtype=np.float32) * np.float32(step))
            d.attrs['name'] = axis
            d.attrs['units'] = 'mm'
        group.create_group('tomviz_scalars')[name] = h5py.SoftLink(
            data.name)
    out = RawStack(path, (nz, nx, ny), np.float32, offset, mode='r+',
                   transpose=(0, 2, 1))  # slabs arrive as (nz, ny, nx)
    out.shape = (nz, ny, nx)  # the volume's shape, as fdk_stream checks
    return out


def open_projections(path: str, raw_shape: Sequence[int] | None = None,
                     raw_dtype: str = 'float32') -> RawStack:
    """Line integrals (n_angles, rows, columns) from a .npy file, or from
    a raw C-ordered file of raw_shape and raw_dtype."""
    if raw_shape is not None:
        expected = int(np.prod(raw_shape)) * np.dtype(raw_dtype).itemsize
        if os.path.getsize(path) != expected:
            raise ValueError(f'{path} has {os.path.getsize(path)} bytes, '
                             f'not the {expected} of {tuple(raw_shape)} '
                             f'{raw_dtype}')
        return RawStack(path, raw_shape, raw_dtype)
    if not str(path).lower().endswith('.npy'):
        raise ValueError(f'{path}: give a .npy file, or the shape of a raw '
                         'file')
    stack = RawStack.npy(path)
    if len(stack.shape) != 3:
        stack.close()
        raise ValueError(f'{path}: expected (angles, rows, columns), got '
                         f'{stack.shape}')
    return stack


def scan_angles(n: int, angles: Sequence[float] | None,
                arc: float, log: Callable[[str], None]) -> np.ndarray:
    """The angles in degrees: the ones given, which must be one per
    projection, else n evenly spaced over arc (the last one step short of
    it, as a full scan does not repeat its first view)."""
    if angles is not None:
        if len(angles) != n:
            raise ValueError(f'{len(angles)} angles for {n} projections')
        return np.asarray(angles, dtype=np.float64)
    log(f'No angles given: {n} projections taken as evenly spaced over '
        f'{arc:g} degrees')
    return np.arange(n) * (arc / n)


def reconstruct_to_file(path: str, output: str,
                        angles: Sequence[float] | None = None,
                        arc: float = 360.0, raw_shape: Sequence[int] |
                        None = None, raw_dtype: str = 'float32',
                        geometry_source: str = 'circular',
                        sod: float = 100.0, sdd: float = 200.0,
                        pixel_size: float = 0.1, offset_u: float = 0.0,
                        offset_v: float = 0.0, clockwise: bool = False,
                        geometry_file: str | None = None,
                        filter_name: str = 'ram-lak',
                        short_scan: str = 'auto', volume_size_xy: int = 0,
                        volume_size_axial: int = 0, voxel_size: float = 0.0,
                        max_threads: int = 8, backend: str = 'auto',
                        memory_gb: float = 0.0,
                        progress: Callable[[float], None] | None = None,
                        should_stop: Callable[[], bool] | None = None,
                        log: Callable[[str], None] | None = None
                        ) -> tuple[VolumeGeometry, dict | None]:
    """FDK of the projections at path into output (.emd, or a raw float32
    (z, y, x) file otherwise). The geometry and volume parameters are the
    Cone-Beam FDK operator's; angles in degrees, or evenly spaced over
    arc when not given; memory_gb: working memory, 0 for half of what is
    available now.

    The volume is written to output + '.part' and renamed to output when
    complete: the file is allocated whole at the start, so a run that
    stops early would otherwise leave a volume of mostly zeros there. A
    run that is cancelled or fails removes it and leaves output as it was.

    Returns (vol_geom, timings); timings is None when cancelled."""
    log = log or (lambda msg: None)
    source = open_projections(path, raw_shape, raw_dtype)
    try:
        n, n_v, n_u = source.shape
        log(f'{n} projections of {n_v} x {n_u}')
        geom = build_geometry(n, n_u, n_v, scan_angles(n, angles, arc, log)
                              if geometry_source != 'file' else None,
                              geometry_source, sod, sdd, pixel_size,
                              offset_u, offset_v, clockwise, geometry_file)
        # The volume is meant to be larger than memory
        vol_geom = build_volume(geom, volume_size_xy, volume_size_axial,
                                voxel_size, check=False)
        nz, ny, nx = vol_geom.shape
        log(f'Volume {nx} x {ny} x {nz} voxels of '
            f'{vol_geom.voxel_size[0]:.4g} mm, {nz * ny * nx * 4 / 1e9:.1f} '
            'GB')
        output = os.fspath(output)
        partial = output + '.part'
        if output.lower().endswith(('.emd', '.h5', '.hdf5')):
            target = create_emd(partial, vol_geom)
        else:
            target = RawStack(partial, vol_geom.shape, mode='w')
        timings = None
        try:
            timings = fdk_stream(
                source, geom, vol_geom, target, filter_name=filter_name,
                short_scan={'on': True, 'off': False}.get(short_scan,
                                                          short_scan),
                backend=backend, threads=max_threads,
                memory_bytes=int(memory_gb * 2 ** 30) if memory_gb > 0
                else default_memory_bytes(),
                progress=progress, should_stop=should_stop, log=log)
        finally:
            target.close()
            if timings is None:  # cancelled or failed
                os.remove(partial)
        if timings is not None:
            os.replace(partial, output)
    finally:
        source.close()
    return vol_geom, timings


def read_preview(path: str, max_voxels: int = 256 ** 3
                 ) -> tuple[np.ndarray, list[float], int]:
    """A strided view of a reconstructed .emd small enough to show:
    (array in Tomviz's (x, y, z) layout, spacing, stride)."""
    import h5py
    with h5py.File(path, 'r') as f:
        d = f['data/tomography/data']
        total = int(np.prod(d.shape))
        stride = max(1, int(np.ceil((total / max_voxels) ** (1 / 3))))
        data = d[::stride, ::stride, ::stride]
        spacing = []
        for name in ('dim1', 'dim2', 'dim3'):
            ax = f[f'data/tomography/{name}'][()]
            spacing.append(float(ax[1] - ax[0]) * stride if len(ax) > 1
                           else 1.0)
    return np.asfortranarray(data), spacing, stride


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog='python -m tomviz.conebeam.reconstruct_file',
        description='Cone-beam FDK from projections on disk into a volume '
        'on disk, a slab at a time, for scans larger than memory.')
    p.add_argument('projections', help='.npy, or raw with --raw-shape: '
                   'line integrals, (angles, rows, columns)')
    p.add_argument('output', help='.emd (opens in Tomviz) or raw float32')
    p.add_argument('--raw-shape', type=int, nargs=3,
                   metavar=('ANGLES', 'ROWS', 'COLUMNS'))
    p.add_argument('--raw-dtype', default='float32')
    g = p.add_argument_group('geometry')
    g.add_argument('--angles', help='text file of angles in degrees, one '
                   'per projection')
    g.add_argument('--arc', type=float, default=360.0,
                   help='degrees covered, when no angles are given')
    g.add_argument('--sod', type=float, default=100.0,
                   help='source to rotation axis, mm')
    g.add_argument('--sdd', type=float, default=200.0,
                   help='source to detector, mm')
    g.add_argument('--pixel-size', type=float, default=0.1,
                   help='detector pixel pitch, mm')
    g.add_argument('--offset-u', type=float, default=0.0,
                   help='detector offset across the axis, pixels')
    g.add_argument('--offset-v', type=float, default=0.0,
                   help='detector offset along the axis, pixels')
    g.add_argument('--clockwise', action='store_true')
    g.add_argument('--vectors', help='ASTRA cone_vec file (12 per row), '
                   'instead of a circular orbit')
    r = p.add_argument_group('reconstruction')
    r.add_argument('--filter', default='ram-lak')
    r.add_argument('--short-scan', default='auto',
                   choices=['auto', 'on', 'off'])
    r.add_argument('--volume-xy', type=int, default=0)
    r.add_argument('--volume-z', type=int, default=0)
    r.add_argument('--voxel-size', type=float, default=0.0)
    r.add_argument('--threads', type=int, default=8)
    r.add_argument('--backend', default='auto',
                   choices=['auto', 'cpu', 'gpu'])
    r.add_argument('--memory-gb', type=float, default=0.0,
                   help='working memory (0: half of what is available)')
    a = p.parse_args(argv)

    start = time.perf_counter()
    last = [0.0]

    def progress(fraction: float) -> None:
        now = time.perf_counter()
        if now - last[0] > 2 or fraction >= 1:
            last[0] = now
            print(f'  {100 * fraction:5.1f} %  {now - start:7.1f} s',
                  flush=True)

    try:
        angles = np.loadtxt(a.angles, ndmin=1) if a.angles else None
        _, t = reconstruct_to_file(
            a.projections, a.output, angles=angles, arc=a.arc,
            raw_shape=a.raw_shape, raw_dtype=a.raw_dtype,
            geometry_source='file' if a.vectors else 'circular',
            sod=a.sod, sdd=a.sdd, pixel_size=a.pixel_size,
            offset_u=a.offset_u, offset_v=a.offset_v,
            clockwise=a.clockwise, geometry_file=a.vectors,
            filter_name=a.filter, short_scan=a.short_scan,
            volume_size_xy=a.volume_xy, volume_size_axial=a.volume_z,
            voxel_size=a.voxel_size, max_threads=a.threads,
            backend=a.backend, memory_gb=a.memory_gb, progress=progress,
            log=print)
    except (RuntimeError, ValueError, OSError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 1
    print(f"Done in {t['total']:.1f} s: {t['slabs']} slabs, reading "
          f"{t['read']:.1f} s, filtering {t['filter']:.1f} s, "
          f"backprojection {t['backproject']:.1f} s, writing "
          f"{t['write']:.1f} s")
    return 0


if __name__ == '__main__':
    sys.exit(main())
