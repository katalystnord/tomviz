"""Local thickness: every voxel of a structure gets the diameter of the
largest ball that contains it and fits inside the structure
(Hildebrand and Ruegsegger, J. Microsc. 185, 67, 1997).

The balls are centered on voxels, with radius the distance to the nearest
voxel outside the structure, so a ball holds the voxels strictly closer to
its center than that. Every ball is painted with its diameter, largest
last, after dropping balls that a neighbouring ball contains on the voxel
grid (Dougherty and Kunzelmann, Microsc. Microanal. 13, 1678, 2007).
The result is exact for that definition. Thicknesses come in steps of the
voxel grid: a plate 9 or 10 voxels thick measures 10.
"""

from collections.abc import Callable
import itertools
from typing import Any

import numpy as np
import scipy.ndimage

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset
from tomviz.projectors.webgpu import (MAX_UPDATES_PER_DISPATCH, forget_gpu,
                                      gpu_backprojector)

# Offsets painted per array operation (about 32 MB of index arrays).
CHUNK = 1 << 22
# Painting writes about 3e8 voxels per second on one CPU core: refuse
# work that would take much more than half an hour, and balls so large
# that their offsets alone take gigabytes.
MAX_WRITES = 10 ** 12
MAX_RADIUS = 200


class TooMuchWork(ValueError):
    pass


def _squared_distances(mask: np.ndarray) -> np.ndarray:
    """Squared distance from every voxel of mask to the nearest False
    voxel, as int32 (exact: computed from the nearest voxel's indices)."""
    nearest = np.empty((3,) + mask.shape, dtype=np.int32)
    scipy.ndimage.distance_transform_edt(mask, return_distances=False,
                                         return_indices=True,
                                         indices=nearest)
    d2 = np.empty(mask.shape, dtype=np.int32)
    y, x = np.ogrid[:mask.shape[1], :mask.shape[2]]
    for z in range(mask.shape[0]):
        d2[z] = ((nearest[0, z] - z) ** 2 + (nearest[1, z] - y) ** 2 +
                 (nearest[2, z] - x) ** 2)
    return d2


def _lattice(max_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Integer offsets p with |p|^2 < max_k as int16, sorted by |p|^2, and
    their squared lengths. The ball of squared radius k is the prefix of
    the points with |p|^2 < k."""
    r = int(np.ceil(np.sqrt(max_k)))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    points, lengths = [], []
    for z in range(-r, r + 1):
        n2 = z * z + y * y + x * x
        iy, ix = np.nonzero(n2 < max_k)
        points.append(np.stack([np.full(iy.size, z), iy - r, ix - r],
                               axis=1).astype(np.int16))
        lengths.append(n2[iy, ix].astype(np.int32))
    points, n2 = np.concatenate(points), np.concatenate(lengths)
    order = np.argsort(n2, kind='stable')
    return points[order], n2[order]


def _ridge(d2: np.ndarray, points: np.ndarray, n2: np.ndarray,
           should_stop: Callable[[], bool] | None = None
           ) -> np.ndarray | None:
    """The voxels whose ball no 26-neighbour's ball contains. d2: squared
    distances, 0 outside the structure. None if stopped."""
    keys = np.arange(int(d2.max()) + 1)
    last = np.searchsorted(n2, keys, side='left') - 1  # end of each ball
    keep = d2 > 0
    padded = np.pad(d2, 1)
    shape = d2.shape
    for off in itertools.product((-1, 0, 1), repeat=3):
        if off == (0, 0, 0):
            continue
        if should_stop is not None and should_stop():
            return None
        # The squared radius a ball at -off needs to hold the ball of
        # squared radius k at the origin: one more than the farthest of
        # its points.
        f = np.zeros(len(points), dtype=np.int32)
        for axis, o in enumerate(off):
            f += (points[:, axis].astype(np.int32) + o) ** 2
        farthest = np.maximum.accumulate(f)
        need = np.where(last >= 0, farthest[np.maximum(last, 0)] + 1, 0)
        neighbour = padded[tuple(slice(1 + o, 1 + o + n)
                                 for o, n in zip(off, shape))]
        keep &= neighbour < need.astype(np.int32)[d2]
    return keep


def local_thickness(
        mask: np.ndarray,
        progress: Callable[[float], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        painter: 'GpuPainter | None' = None,
        on_gpu_failure: Callable[[Exception], None] | None = None
        ) -> np.ndarray | None:
    """Local thickness in voxels of the True voxels of mask, 0 elsewhere,
    as float32 in Fortran order. Voxels outside the array do not count as
    outside the structure. progress(fraction) is called as it goes;
    should_stop() is polled, and when it says True this returns None.
    painter: paint the balls on this GPU (see choose_painter), else on
    the CPU; the rest runs on the CPU. If the GPU fails, painting goes on
    on the CPU after on_gpu_failure(error) is called, or without it the
    error is raised.
    Raises ValueError if no voxel is outside the structure, and
    TooMuchWork (a ValueError) if the structure is too thick for the
    voxel grid."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError('The volume must be 3D')
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.float32, order='F')
    if mask.all():
        raise ValueError('No voxel lies outside the structure; check the '
                         'threshold and the phase')
    d2 = _squared_distances(mask)
    if progress is not None:
        progress(0.05)
    radius = float(np.sqrt(d2.max()))
    if radius > MAX_RADIUS:
        raise TooMuchWork(
            f'The structure is up to {2 * radius:.0f} voxels thick, more '
            f'than this can measure ({2 * MAX_RADIUS}); bin the volume, or '
            'crop it to the sample')
    points, n2 = _lattice(int(d2.max()))
    ridge = _ridge(d2, points, n2, should_stop)
    if ridge is None:
        return None
    centers = np.argwhere(ridge)
    del ridge
    k = d2[tuple(centers.T)]
    del d2
    order = np.argsort(k, kind='stable')
    centers, k = centers[order], k[order]
    sizes = np.searchsorted(n2, k, side='left')
    total = float(sizes.sum())
    if total > MAX_WRITES:
        raise TooMuchWork(
            f'Measuring this would take {total / 3e8 / 3600:.0f} hours or '
            'more: it has large open regions. Crop the volume to the '
            'sample, so that the air around it is not measured, or bin it')
    if progress is not None:
        progress(0.1)

    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    ends = np.r_[starts[1:], len(k)]
    groups = [(int(s), int(e), int(k[s]), int(sizes[s]))
              for s, e in zip(starts, ends)]

    def paint_progress(fraction: float) -> None:
        if progress is not None:
            progress(0.1 + 0.9 * fraction)

    if painter is None:
        out = _paint_cpu(mask.shape, centers, groups, points, total,
                         paint_progress, should_stop)
    else:
        try:
            out = painter.paint(mask.shape, centers, groups, points, total,
                                paint_progress, should_stop)
        except Exception as e:
            if on_gpu_failure is None:
                raise
            on_gpu_failure(e)
            out = _paint_cpu(mask.shape, centers, groups, points, total,
                             paint_progress, should_stop)
    return None if out is None else np.asfortranarray(out)


def _paint_cpu(shape: tuple[int, ...], centers: np.ndarray,
               groups: list[tuple[int, int, int, int]], points: np.ndarray,
               total: float, progress: Callable[[float], None],
               should_stop: Callable[[], bool] | None) -> np.ndarray | None:
    """Paint the balls, groups of (start, end, squared radius, size) of
    centers in order of size, each voxel keeping the largest diameter."""
    # Pad so that balls never leave the array: no bounds checks.
    pad = int(np.ceil(np.sqrt(groups[-1][2])))
    out = np.zeros(tuple(n + 2 * pad for n in shape), dtype=np.float32)
    strides = np.array([out.shape[1] * out.shape[2], out.shape[2], 1])
    offsets = points.astype(np.int64) @ strides
    flat_out = out.reshape(-1)
    flat_centers = (centers + pad) @ strides
    done = 0.0
    # Smallest balls first, so each voxel keeps the largest.
    for s, e, k, size in groups:
        ball = offsets[:size]
        diameter = np.float32(2 * np.sqrt(k))
        per = max(1, CHUNK // size)
        for a in range(s, e, per):
            if should_stop is not None and should_stop():
                return None
            b = min(e, a + per)
            flat_out[(flat_centers[a:b, None] + ball).ravel()] = diameter
            done += (b - a) * size
            progress(done / total)
    return out[tuple(slice(pad, pad + n) for n in shape)]


PAINT_SHADER = """
struct Params {
    shape: vec4<u32>,     // n0, n1, n2 of the volume, first slice z0
    slab_end: u32,        // slices z0 to slab_end are in out
    n_centers: u32,
    first_offset: u32,
    n_offsets: u32,
    value: u32,           // the diameter, float32 bits
};

@group(0) @binding(0) var<storage, read_write> out: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> centers: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> offsets: array<vec4<i32>>;
@group(0) @binding(3) var<uniform> p: Params;

// One thread per center and offset. Positive float32 values compare in
// the same order as their bits as u32, so atomicMax keeps the largest
// diameter whatever order the threads and dispatches run in.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let i = gid.y;
    if (j >= p.n_offsets || i >= p.n_centers) {
        return;
    }
    let q = centers[i].xyz + offsets[p.first_offset + j].xyz;
    let n = vec3<i32>(p.shape.xyz);
    if (q.x < i32(p.shape.w) || q.x >= i32(p.slab_end) || q.y < 0 ||
            q.y >= n.y || q.z < 0 || q.z >= n.z) {
        return;
    }
    let index = (u32(q.x) - p.shape.w) * p.shape.y * p.shape.z +
                u32(q.y) * p.shape.z + u32(q.z);
    atomicMax(&out[index], p.value);
}
"""

# Centers per dispatch: workgroup counts stop at 65535 in each dimension.
MAX_GROUPS = 65535
# Thin slabs make each ball launch all its offsets in every slab it
# reaches: give the work to the CPU beyond this many times its own.
MAX_SLAB_OVERHEAD = 8


class DoesNotFit(RuntimeError):
    """The problem does not suit this GPU; the GPU itself is fine."""


class GpuPainter:
    """Ball painting on the WebGPU device the reconstructions use."""

    def __init__(self, gpu: Any) -> None:
        """gpu: tomviz.projectors.webgpu's backprojector, for its device."""
        self.wgpu = gpu.wgpu
        self.device = gpu.device
        self.max_binding = gpu.max_binding
        self.description = gpu.description
        module = self.device.create_shader_module(code=PAINT_SHADER)
        self.pipeline = self.device.create_compute_pipeline(
            layout='auto', compute={'module': module, 'entry_point': 'main'})
        self._fence = self.device.create_buffer(
            size=4, usage=self.wgpu.BufferUsage.COPY_SRC)

    def paint(self, shape: tuple[int, ...], centers: np.ndarray,
              groups: list[tuple[int, int, int, int]], points: np.ndarray,
              total: float, progress: Callable[[float], None],
              should_stop: Callable[[], bool] | None,
              slab: int | None = None) -> np.ndarray | None:
        """As _paint_cpu. slab: slices per pass (default: as many as fit
        in one GPU buffer)."""
        wgpu = self.wgpu
        n0, n1, n2 = shape
        plane = n1 * n2
        if plane * 4 > self.max_binding:
            raise DoesNotFit(f'A single {n1} x {n2} slice is too large for '
                             'this GPU')
        largest = max(group[3] for group in groups)
        if largest * 16 > self.max_binding:
            raise DoesNotFit('The largest balls are too large for this GPU')
        slab = min(n0, slab or self.max_binding // (4 * plane))
        slabs = [(z0, min(n0, z0 + slab)) for z0 in range(0, n0, slab)]

        def near(group: tuple[int, int, int, int], z0: int,
                 z1: int) -> np.ndarray:
            """The centers of a group whose balls reach slices z0 to z1."""
            s, e, k, _ = group
            r = int(np.ceil(np.sqrt(k)))
            c0 = centers[s:e, 0]
            return s + np.flatnonzero((c0 + r >= z0) & (c0 - r < z1))

        work = float(sum(len(near(g, z0, z1)) * g[3]
                         for z0, z1 in slabs for g in groups))
        if work > MAX_SLAB_OVERHEAD * total:
            raise DoesNotFit('The slices are too large for this GPU to hold '
                             'enough of them at once')
        offsets = np.zeros((largest, 4), dtype=np.int32)
        offsets[:, :3] = points[:largest]
        offset_buf = self.device.create_buffer_with_data(
            data=offsets, usage=wgpu.BufferUsage.STORAGE)
        quads = np.zeros((len(centers), 4), dtype=np.int32)
        quads[:, :3] = centers
        out = np.zeros(shape, dtype=np.float32)
        done = 0.0
        try:
            for z0, z1 in slabs:
                out_buf = self.device.create_buffer(
                    size=(z1 - z0) * plane * 4,
                    usage=wgpu.BufferUsage.STORAGE |
                    wgpu.BufferUsage.COPY_SRC)
                try:
                    for group in groups:
                        if should_stop is not None and should_stop():
                            return None
                        reach = near(group, z0, z1)
                        if not len(reach):
                            continue
                        k, size = group[2], group[3]
                        value = np.float32(2 * np.sqrt(k)).view(np.uint32)
                        self._paint(out_buf, quads[reach], offset_buf,
                                    size, (n0, n1, n2, z0, z1), value)
                        # Wait, so that cancel stays responsive
                        self.device.queue.read_buffer(self._fence)
                        done += len(reach) * size
                        progress(done / work)
                    out[z0:z1] = np.frombuffer(
                        self.device.queue.read_buffer(out_buf),
                        dtype=np.float32).reshape(z1 - z0, n1, n2)
                finally:
                    out_buf.destroy()
        finally:
            offset_buf.destroy()
        return out

    def _paint(self, out_buf: Any, quads: np.ndarray, offset_buf: Any,
               size: int, region: tuple[int, int, int, int, int],
               value: np.uint32) -> None:
        """Paint the balls of size offsets at quads into out_buf, the
        slices region[3] to region[4] of a volume region[:3]."""
        wgpu = self.wgpu
        per_x = MAX_GROUPS * 64
        per_dispatch = max(1, MAX_UPDATES_PER_DISPATCH // size)
        for a in range(0, len(quads), min(MAX_GROUPS, per_dispatch)):
            b = min(len(quads), a + min(MAX_GROUPS, per_dispatch))
            center_buf = self.device.create_buffer_with_data(
                data=np.ascontiguousarray(quads[a:b]),
                usage=wgpu.BufferUsage.STORAGE)
            for j0 in range(0, size, per_x):
                n = min(size - j0, per_x)
                # 48 bytes: uniforms come in multiples of 16.
                params = np.array([*region, b - a, j0, n, value, 0, 0, 0],
                                  dtype=np.uint32)
                param_buf = self.device.create_buffer_with_data(
                    data=params, usage=wgpu.BufferUsage.UNIFORM)
                bind = self.device.create_bind_group(
                    layout=self.pipeline.get_bind_group_layout(0),
                    entries=[{'binding': i, 'resource': {'buffer': buf}}
                             for i, buf in enumerate(
                                 [out_buf, center_buf, offset_buf,
                                  param_buf])])
                encoder = self.device.create_command_encoder()
                compute = encoder.begin_compute_pass()
                compute.set_pipeline(self.pipeline)
                compute.set_bind_group(0, bind)
                compute.dispatch_workgroups(-(-n // 64), b - a)
                compute.end()
                self.device.queue.submit([encoder.finish()])
                param_buf.destroy()
            center_buf.destroy()


def _self_test(painter: GpuPainter) -> None:
    """Paint a small problem in two slabs and compare with the CPU."""
    f = scipy.ndimage.gaussian_filter(
        np.random.default_rng(3).random((9, 12, 10)), 1.5)
    mask = f > np.median(f)
    d2 = _squared_distances(mask)
    points, n2 = _lattice(int(d2.max()))
    centers = np.argwhere(d2 > 0)
    k = d2[tuple(centers.T)]
    order = np.argsort(k, kind='stable')
    centers, k = centers[order], k[order]
    sizes = np.searchsorted(n2, k, side='left')
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    groups = [(int(a), int(b), int(k[a]), int(sizes[a]))
              for a, b in zip(starts, np.r_[starts[1:], len(k)])]
    args = (mask.shape, centers, groups, points, float(sizes.sum()),
            lambda f: None, None)
    expected = _paint_cpu(*args)
    got = painter.paint(*args, slab=4)
    if not np.array_equal(got, expected):
        raise RuntimeError('the GPU painted wrong values in a self-test')


def choose_painter(backend: str = 'auto') -> tuple['GpuPainter | None', str]:
    """(GPU painter or None for the CPU, description) for backend 'cpu',
    'gpu' or 'auto', as choose_backprojector does: 'gpu' raises
    RuntimeError if no GPU works, 'auto' then says why it uses the CPU."""
    if backend not in ('auto', 'cpu', 'gpu'):
        raise ValueError(f"Unknown backend {backend!r}; choose 'auto', "
                         "'cpu' or 'gpu'")
    if backend == 'cpu':
        return None, 'CPU'
    try:
        gpu = gpu_backprojector()
        # Kept with the device, so that it goes when forget_gpu() drops
        # the device; a failed self-test, too, is remembered until then.
        painter = getattr(gpu, 'thickness_painter', None)
        if painter is None:
            try:
                painter = GpuPainter(gpu)
                _self_test(painter)
            except Exception as e:
                painter = str(e) or type(e).__name__
            gpu.thickness_painter = painter
        if isinstance(painter, str):
            raise RuntimeError(painter)
        return painter, painter.description
    except RuntimeError as e:
        if backend == 'gpu':
            raise RuntimeError(f'No GPU available: {e}') from e
        return None, f'CPU ({e})'


class LocalThickness(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, threshold: float = 0.5,
                  phase: str = 'above', backend: str = 'auto') -> dict | None:
        """Measure the local thickness of the voxels at or above the
        threshold (phase 'above'), or below it ('below', for pores), in
        the units of the voxel size."""
        scalars = dataset.active_scalars
        if scalars is None:
            raise RuntimeError('No scalars found!')
        if phase not in ('above', 'below'):
            raise ValueError(f"Unknown phase {phase!r}; choose 'above' or "
                             "'below'")
        spacing = np.asarray(dataset.spacing, dtype=float)
        if not np.allclose(spacing, spacing[0], rtol=1e-3):
            raise RuntimeError(
                'Local thickness needs cubic voxels, but the voxel size is '
                f'{tuple(spacing)}; resample the volume first')
        # NaN is in neither phase.
        mask = (scalars >= threshold if phase == 'above'
                else scalars < threshold)

        self.progress.maximum = 100
        self.progress.value = 0
        self.progress.message = 'Measuring local thickness'

        def progress(fraction: float) -> None:
            self.progress.value = int(round(100 * fraction))

        try:
            painter, where = choose_painter(backend)
        except ValueError as e:
            raise RuntimeError(str(e)) from e
        self.progress.message = f'Measuring local thickness on the {where}'

        def on_gpu_failure(e: Exception) -> None:
            """In 'auto', the CPU takes over the painting."""
            if not isinstance(e, DoesNotFit):
                forget_gpu()  # set it up again next time
            reason = str(e) or type(e).__name__
            self.progress.message = ('Measuring local thickness on the CPU '
                                     f'(the GPU could not: {reason})')

        try:
            thickness = local_thickness(
                mask, progress=progress, should_stop=lambda: self.canceled,
                painter=painter,
                on_gpu_failure=None if backend == 'gpu' else on_gpu_failure)
        except ValueError as e:
            raise RuntimeError(str(e)) from e
        if thickness is None:
            return None
        thickness *= np.float32(spacing[0])

        values = thickness[mask]
        if values.size:
            row = [values.mean(), values.std(), values.max()]
        else:
            row = [0.0, 0.0, 0.0]
        table = tomviz.utils.make_spreadsheet(
            ['Mean Thickness', 'Standard Deviation', 'Maximum Thickness'],
            np.array([row]))

        child = dataset.create_child_dataset()
        child.active_scalars = thickness
        return {'thickness_map': child, 'thickness': table}
