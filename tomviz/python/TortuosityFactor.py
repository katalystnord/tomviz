"""Tortuosity factor and effective diffusivity, by diffusion simulation.

Steady-state diffusion through one phase between two opposite faces of
the volume, with the concentration held at 1 and 0 half a voxel outside
them and no flux through the other faces. The relative effective
diffusivity D_eff / D is the flux times the length, over the face's
area; the tortuosity factor is tau = epsilon D / D_eff, with epsilon the
volume fraction of the phase (Cooper et al., SoftwareX 5:203, 2016).
Only the part of the phase that connects the two faces carries flux.
This is the scheme of TauFactor, solved here by conjugate gradients.

Unlike the geometric Tortuosity operator, this is the tortuosity
factor that battery, fuel cell and membrane models take.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable
import os
import threading

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset
from tomviz.projectors.webgpu import forget_gpu, gpu_backprojector

# Face neighbours
FACES = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                  [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                  [[0, 0, 0], [0, 1, 0], [0, 0, 0]]], dtype=bool)
AXES = ('x', 'y', 'z')
# Converged when the residual is this small against the right-hand side,
# and the flux in and the flux out agree to this fraction
TOLERANCE = 1e-6
FLUX_TOLERANCE = 1e-3
# Each float32 solve on the GPU reduces its residual as far as still
# needed, but not below this. In float32 the true residual stops
# following below about 1e-4; measured, this one solve then usually
# finishes, with the fewest iterations. The float64 residual on the CPU
# checks it and corrects it.
INNER_TOLERANCE = 1e-5
# Workgroups of 256 threads per dispatch; each thread loops over voxels
GROUPS = 1024
# GPU iterations per submission, between the checks for a stop
CHUNK = 25
COLUMNS = ['Tortuosity Factor', 'Relative Effective Diffusivity',
           'Volume Fraction', 'Percolating Volume Fraction', 'Iterations',
           'Flux Mismatch (%)']


class NotConverged(RuntimeError):
    pass


class DoesNotFit(RuntimeError):
    """The volume is too large for this GPU; the GPU itself is fine."""


def through(phase: np.ndarray) -> np.ndarray:
    """The voxels of phase connected (through faces) to both the first
    and the last slice along axis 0."""
    from scipy import ndimage

    parts, _ = ndimage.label(phase, structure=FACES)
    ends = np.intersect1d(np.unique(parts[0]), np.unique(parts[-1]))
    return np.isin(parts, ends[ends > 0])


def _bonds(m: np.ndarray) -> list[np.ndarray]:
    """The bonds of the mask m to the next voxel along each axis."""
    bonds = []
    for a in range(3):
        g = np.zeros(m.shape, dtype=bool)
        here = [slice(None)] * 3
        here[a] = slice(None, -1)
        there = [slice(None)] * 3
        there[a] = slice(1, None)
        g[tuple(here)] = m[tuple(here)] & m[tuple(there)]
        bonds.append(g)
    return bonds


def diffuse(phase: np.ndarray, axis: int = 0, threads: int = 1,
            max_iterations: int | None = None,
            progress: Callable[[float], None] | None = None,
            should_stop: Callable[[], bool] | None = None,
            gpu: 'GpuSolver | None' = None) -> dict | None:
    """Solve steady diffusion through a 3D mask phase along axis. A dict
    with the relative effective diffusivity 'D', the 'concentration'
    (float32, the shape of phase, 0 outside the connected phase), the
    'iterations', the flux 'mismatch' (fraction), and the 'percolating'
    voxel count. None if stopped; NotConverged if max_iterations
    (default 200 times the length plus 10000, more than any sample near
    percolation measured needed) are not enough.

    gpu: solve on this GPU (see choose_solver), in float32 steps that a
    float64 residual on the CPU corrects, to the same accuracy. It raises
    DoesNotFit if the volume is too large for it."""
    if phase.ndim != 3:
        raise ValueError('The volume must be 3D')
    # Transport along the first axis, slabs contiguous
    m = np.ascontiguousarray(np.moveaxis(phase, axis, 0), dtype=bool)
    m = through(m)
    n = m.shape[0]
    result = {'D': 0.0, 'iterations': 0, 'mismatch': 0.0,
              'percolating': int(m.sum())}
    if not result['percolating']:
        result['concentration'] = np.zeros(phase.shape, np.float32,
                                           order='F')
        return result
    if max_iterations is None:
        max_iterations = 200 * n + 10000
    bonds = _bonds(m)
    # At most 6 neighbours and 2 reservoir bonds
    diagonal = np.zeros(m.shape, dtype=np.uint8)
    for a, g in enumerate(bonds):
        there = [slice(None)] * 3
        there[a] = slice(1, None)
        here = [slice(None)] * 3
        here[a] = slice(None, -1)
        diagonal += g
        diagonal[tuple(there)] += g[tuple(here)]
    # Half a voxel to the reservoirs: twice the conductance
    diagonal[0] += np.uint8(2) * m[0]
    diagonal[-1] += np.uint8(2) * m[-1]
    # The right-hand side is 2 on the inlet face of the network, 0 elsewhere
    inlet = 2 * m[0]

    cuts = np.linspace(0, n, min(4 * threads, n) + 1).astype(int)
    slabs = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]

    def apply(x: np.ndarray, y: np.ndarray, a: int, b: int) -> None:
        """y = A x on slices a to b."""
        part = diagonal[a:b] * x[a:b]
        g1, g2 = bonds[1][a:b, :-1], bonds[2][a:b, :, :-1]
        part[:, :-1] -= g1 * x[a:b, 1:]
        part[:, 1:] -= g1 * x[a:b, :-1]
        part[:, :, :-1] -= g2 * x[a:b, :, 1:]
        part[:, :, 1:] -= g2 * x[a:b, :, :-1]
        # Along axis 0, reading one slice beyond the slab
        up = min(b, n - 1)
        part[:up - a] -= bonds[0][a:up] * x[a + 1:up + 1]
        low = max(a, 1)
        part[low - a:] -= bonds[0][low - 1:b - 1] * x[low - 1:b - 1]
        y[a:b] = part

    x = np.where(m, (1 - (np.arange(n) + 0.5) / n)[:, None, None], 0.0)
    r = np.empty_like(x)

    def fluxes() -> tuple[float, float]:
        return (2 * float((1 - x[0])[m[0]].sum()),
                2 * float(x[-1][m[-1]].sum()))

    with ThreadPoolExecutor(threads) as pool:
        def each(f: Callable[[int, int], object]) -> list:
            return list(pool.map(lambda s: f(*s), slabs))

        def dot(u: np.ndarray, v: np.ndarray) -> float:
            # einsum, not vdot: vdot calls BLAS, which starts threads of
            # its own inside these
            return sum(each(lambda a, b: float(
                np.einsum('ijk,ijk->', u[a:b], v[a:b]))))

        norm = np.sqrt(float((inlet.astype(np.float64) ** 2).sum()))
        first = None
        shown = 0.0

        def watch(residual: float) -> bool:
            """Report progress, never less than before; False to stop."""
            nonlocal first, shown
            if should_stop is not None and should_stop():
                return False
            if progress is not None and residual > 0:
                first = first or residual
                shown = max(shown, min(1.0, np.log(first / residual) /
                                       np.log(first / TOLERANCE)))
                progress(shown)
            return True

        def done(iteration: int, residual: float) -> bool | None:
            """True when converged, None to stop; raises NotConverged."""
            if residual < TOLERANCE:
                flux_in, flux_out = fluxes()
                mismatch = abs(flux_in - flux_out) / (flux_in + flux_out) * 2
                if mismatch < FLUX_TOLERANCE:
                    area = m.shape[1] * m.shape[2]
                    result.update(D=(flux_in + flux_out) / 2 * n / area,
                                  iterations=iteration, mismatch=mismatch)
                    return True
            if iteration >= max_iterations:
                raise NotConverged(
                    f'The diffusion did not converge in {max_iterations} '
                    f'iterations (residual {residual:.1e})')
            return False if watch(residual) else None

        def conjugate_gradients() -> bool:
            """Jacobi-preconditioned, in float64; False if stopped."""
            inverse = np.divide(1, diagonal,
                                out=np.zeros(m.shape, np.float32),
                                where=diagonal > 0, dtype=np.float32)
            q = np.empty_like(x)
            # The preconditioned residual shares q's memory: in each slab,
            # q is used up before z is written there
            z = q
            d = np.empty_like(x)

            def start(a: int, b: int) -> None:
                apply(x, q, a, b)
                np.negative(q[a:b], out=r[a:b])
                if a == 0:
                    r[0] += inlet
                np.multiply(inverse[a:b], r[a:b], out=z[a:b])
                d[a:b] = z[a:b]

            each(start)
            rz = dot(r, z)
            iteration = 0
            while True:
                residual = np.sqrt(dot(r, r)) / norm
                # Every 10 iterations: the stop and progress checks
                if residual < TOLERANCE or iteration % 10 == 0 or \
                        iteration >= max_iterations:
                    state = done(iteration, residual)
                    if state is not False:
                        return bool(state)
                each(lambda a, b: apply(d, q, a, b))
                alpha = rz / dot(d, q)

                def step(a: int, b: int) -> None:
                    x[a:b] += alpha * d[a:b]
                    r[a:b] -= alpha * q[a:b]
                    np.multiply(inverse[a:b], r[a:b], out=z[a:b])

                each(step)
                rz, previous = dot(r, z), rz
                beta = rz / previous
                each(lambda a, b: np.add(z[a:b], beta * d[a:b], out=d[a:b]))
                iteration += 1

        if gpu is not None:
            def true_residual() -> float:
                def part(a: int, b: int) -> None:
                    apply(x, r, a, b)
                    np.negative(r[a:b], out=r[a:b])
                    if a == 0:
                        r[0] += inlet
                each(part)
                return np.sqrt(dot(r, r)) / norm

            def correct(e: np.ndarray, scale: float) -> None:
                def part(a: int, b: int) -> None:
                    x[a:b] += scale * e[a:b]
                each(part)

            solved = _refine(gpu, _flags(m, bonds), r, norm, max_iterations,
                             true_residual, correct, done, watch)
        else:
            solved = conjugate_gradients()
        if not solved:
            return None

    result['concentration'] = np.asfortranarray(
        np.moveaxis(x, 0, axis), dtype=np.float32)
    return result


def _flags(m: np.ndarray, bonds: list[np.ndarray]) -> np.ndarray:
    """The GPU's description of the network, one uint32 per voxel: bits 0
    to 5 for the bonds to the next and the previous voxel along axes 2,
    1 and 0, bits 6 and 7 for the inlet and the outlet."""
    f = np.zeros(m.shape, np.uint32)
    for bit, a in ((0, 2), (2, 1), (4, 0)):
        g = bonds[a]
        f |= g.astype(np.uint32) << bit
        here = [slice(None)] * 3
        here[a] = slice(None, -1)
        there = [slice(None)] * 3
        there[a] = slice(1, None)
        f[tuple(there)] |= g[tuple(here)].astype(np.uint32) << (bit + 1)
    f[0] |= m[0].astype(np.uint32) << 6
    f[-1] |= m[-1].astype(np.uint32) << 7
    return f


def _refine(gpu: 'GpuSolver', flags: np.ndarray, r: np.ndarray,
            norm: float, max_iterations: int,
            residual: Callable[[], float],
            correct: Callable[[np.ndarray, float], None],
            done: Callable[[int, float], bool | None],
            watch: Callable[[float], bool]) -> bool:
    """Iterative refinement: residual() computes r in float64 on the CPU,
    the GPU solves for the correction in float32, and correct(e, scale)
    adds it. False if stopped."""
    # One solve at a time: pipelines run on threads of their own, and the
    # solver's buffers are shared
    with gpu.lock:
        return _refine_locked(gpu, flags, r, norm, max_iterations, residual,
                              correct, done, watch)


def _refine_locked(gpu: 'GpuSolver', flags: np.ndarray, r: np.ndarray,
                   norm: float, max_iterations: int,
                   residual: Callable[[], float],
                   correct: Callable[[np.ndarray, float], None],
                   done: Callable[[int, float], bool | None],
                   watch: Callable[[float], bool]) -> bool:
    gpu.load(flags)
    try:
        iterations = 0
        previous = np.inf
        while True:
            now = residual()
            state = done(iterations, now)
            if state is None:
                return False
            if state:
                return True
            # Below the tolerance, only the fluxes still disagree: then
            # each solve goes as far as float32 does
            if now >= TOLERANCE and not now < previous / 2:
                raise RuntimeError('The solve on the GPU stopped improving '
                                   f'(residual {now:.1e})')
            previous = now
            scale = now * norm
            e, k = gpu.solve((r / scale).astype(np.float32),
                             max(INNER_TOLERANCE, min(TOLERANCE / now / 2,
                                                      0.1)),
                             max_iterations - iterations,
                             lambda inner: watch(now * inner))
            if e is None:
                return False
            if not np.isfinite(e).all():
                raise RuntimeError('The GPU gave non-finite values')
            iterations += k
            correct(e.reshape(r.shape), scale)
    finally:
        gpu.release()


SHADER = """
struct Params { n0: u32, n1: u32, n2: u32, count: u32, groups: u32 }

@group(0) @binding(0) var<storage, read> flags: array<u32>;
@group(0) @binding(1) var<storage, read_write> e: array<f32>;
@group(0) @binding(2) var<storage, read_write> r: array<f32>;
@group(0) @binding(3) var<storage, read_write> d: array<f32>;
@group(0) @binding(4) var<storage, read_write> q: array<f32>;
@group(0) @binding(5) var<storage, read_write> partial: array<f32>;
// 0 rz, 1 alpha, 2 beta, 3 rr
@group(0) @binding(6) var<storage, read_write> scalars: array<f32>;
@group(0) @binding(7) var<uniform> p: Params;

var<workgroup> sum0: array<f32, 256>;
var<workgroup> sum1: array<f32, 256>;

// Bits 0 to 5: bonds to the next and previous voxel along axes 2, 1, 0.
// Bits 6 and 7: the inlet and outlet reservoirs (2 each on the diagonal).
fn diagonal(f: u32) -> f32 {
    return f32(countOneBits(f & 63u) + 2u * countOneBits(f >> 6u));
}

fn inverse(f: u32) -> f32 {
    let g = diagonal(f);
    return select(0.0, 1.0 / g, g > 0.0);
}

fn total(lid: u32) {
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            sum0[lid] += sum0[lid + s];
            sum1[lid] += sum1[lid + s];
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn start(@builtin(global_invocation_id) gid: vec3<u32>,
         @builtin(local_invocation_index) lid: u32,
         @builtin(workgroup_id) wid: vec3<u32>) {
    var a = 0.0;
    var b = 0.0;
    for (var i = gid.x; i < p.count; i += p.groups * 256u) {
        let z = inverse(flags[i]) * r[i];
        e[i] = 0.0;
        d[i] = z;
        a += r[i] * z;
        b += r[i] * r[i];
    }
    sum0[lid] = a;
    sum1[lid] = b;
    total(lid);
    if (lid == 0u) {
        partial[2u * wid.x] = sum0[0];
        partial[2u * wid.x + 1u] = sum1[0];
    }
}

@compute @workgroup_size(256)
fn apply(@builtin(global_invocation_id) gid: vec3<u32>,
         @builtin(local_invocation_index) lid: u32,
         @builtin(workgroup_id) wid: vec3<u32>) {
    let plane = p.n1 * p.n2;
    var a = 0.0;
    for (var i = gid.x; i < p.count; i += p.groups * 256u) {
        let f = flags[i];
        var y = diagonal(f) * d[i];
        if ((f & 1u) != 0u) { y -= d[i + 1u]; }
        if ((f & 2u) != 0u) { y -= d[i - 1u]; }
        if ((f & 4u) != 0u) { y -= d[i + p.n2]; }
        if ((f & 8u) != 0u) { y -= d[i - p.n2]; }
        if ((f & 16u) != 0u) { y -= d[i + plane]; }
        if ((f & 32u) != 0u) { y -= d[i - plane]; }
        q[i] = y;
        a += d[i] * y;
    }
    sum0[lid] = a;
    sum1[lid] = 0.0;
    total(lid);
    if (lid == 0u) {
        partial[2u * wid.x] = sum0[0];
    }
}

@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) gid: vec3<u32>,
          @builtin(local_invocation_index) lid: u32,
          @builtin(workgroup_id) wid: vec3<u32>) {
    let alpha = scalars[1];
    var a = 0.0;
    var b = 0.0;
    for (var i = gid.x; i < p.count; i += p.groups * 256u) {
        e[i] += alpha * d[i];
        let s = r[i] - alpha * q[i];
        r[i] = s;
        let z = inverse(flags[i]) * s;
        a += s * z;
        b += s * s;
    }
    sum0[lid] = a;
    sum1[lid] = b;
    total(lid);
    if (lid == 0u) {
        partial[2u * wid.x] = sum0[0];
        partial[2u * wid.x + 1u] = sum1[0];
    }
}

@compute @workgroup_size(256)
fn direction(@builtin(global_invocation_id) gid: vec3<u32>) {
    let beta = scalars[2];
    for (var i = gid.x; i < p.count; i += p.groups * 256u) {
        d[i] = inverse(flags[i]) * r[i] + beta * d[i];
    }
}

// One workgroup: add up the partial sums.
fn gather(lid: u32) {
    var a = 0.0;
    var b = 0.0;
    for (var g = lid; g < p.groups; g += 256u) {
        a += partial[2u * g];
        b += partial[2u * g + 1u];
    }
    sum0[lid] = a;
    sum1[lid] = b;
    total(lid);
}

@compute @workgroup_size(256)
fn first(@builtin(local_invocation_index) lid: u32) {
    gather(lid);
    if (lid == 0u) {
        scalars[0] = sum0[0];
        scalars[3] = sum1[0];
    }
}

@compute @workgroup_size(256)
fn step(@builtin(local_invocation_index) lid: u32) {
    gather(lid);
    if (lid == 0u) {
        scalars[1] = select(0.0, scalars[0] / sum0[0], sum0[0] > 0.0);
    }
}

@compute @workgroup_size(256)
fn next(@builtin(local_invocation_index) lid: u32) {
    gather(lid);
    if (lid == 0u) {
        scalars[2] = select(0.0, sum0[0] / scalars[0], scalars[0] > 0.0);
        scalars[0] = sum0[0];
        scalars[3] = sum1[0];
    }
}
"""

ENTRIES = ('start', 'apply', 'update', 'direction', 'first', 'step', 'next')
# Run by one workgroup
GATHERS = ('first', 'step', 'next')


class GpuSolver:
    """Float32 conjugate gradients on the WebGPU device the
    reconstructions use. The iteration runs on the GPU, the step sizes
    included; the CPU only reads the residual between chunks."""

    def __init__(self, gpu: Any) -> None:
        """gpu: tomviz.projectors.webgpu's backprojector, for its device."""
        wgpu = self.wgpu = gpu.wgpu
        self.device = gpu.device
        self.description = gpu.description
        limits = self.device.limits
        # One float32 array of the volume must fit in a binding: up to the
        # device's limit, not half of it as for the backprojector, since
        # 512^3 already needs 537 MB
        self.max_binding = int(min(limits['max-storage-buffer-binding-size'],
                                   limits['max-buffer-size']))
        kind = wgpu.BufferBindingType
        kinds = [kind.read_only_storage] + [kind.storage] * 6 + [kind.uniform]
        self.layout = self.device.create_bind_group_layout(entries=[
            {'binding': i, 'visibility': wgpu.ShaderStage.COMPUTE,
             'buffer': {'type': k}} for i, k in enumerate(kinds)])
        layout = self.device.create_pipeline_layout(
            bind_group_layouts=[self.layout])
        module = self.device.create_shader_module(code=SHADER)
        self.pipelines = {e: self.device.create_compute_pipeline(
            layout=layout, compute={'module': module, 'entry_point': e})
            for e in ENTRIES}
        self.buffers: list[Any] = []
        self.lock = threading.Lock()

    def load(self, flags: np.ndarray) -> None:
        """Put the network (see _flags) on the GPU."""
        usage = self.wgpu.BufferUsage
        count = flags.size
        if count * 4 > self.max_binding:
            raise DoesNotFit(f'The volume is too large for this GPU (at most '
                             f'{self.max_binding // 4} voxels)')
        self.release()
        self.count = count
        self.groups = min(GROUPS, -(-count // 256))
        params = np.array([*flags.shape, count, self.groups, 0, 0, 0],
                          np.uint32)
        try:
            self.buffers.append(self.device.create_buffer_with_data(
                data=np.ascontiguousarray(flags).ravel(),
                usage=usage.STORAGE))
            # The correction, the residual, the direction, and A times it
            for _ in range(4):
                self.buffers.append(self.device.create_buffer(
                    size=count * 4,
                    usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST))
            self.buffers.append(self.device.create_buffer(
                size=self.groups * 8, usage=usage.STORAGE))
            self.buffers.append(self.device.create_buffer(
                size=16, usage=usage.STORAGE | usage.COPY_SRC))
            self.buffers.append(self.device.create_buffer_with_data(
                data=params, usage=usage.UNIFORM))
            self.bind = self.device.create_bind_group(
                layout=self.layout,
                entries=[{'binding': i, 'resource': {'buffer': b}}
                         for i, b in enumerate(self.buffers)])
        except Exception:
            self.release()
            raise

    def release(self) -> None:
        for b in self.buffers:
            b.destroy()
        self.buffers = []

    def _pass(self, encoder: Any, entry: str) -> None:
        compute = encoder.begin_compute_pass()
        compute.set_pipeline(self.pipelines[entry])
        compute.set_bind_group(0, self.bind)
        compute.dispatch_workgroups(1 if entry in GATHERS else self.groups)
        compute.end()

    def _run(self, entries: tuple[str, ...], times: int = 1) -> np.ndarray:
        """Run the entry points times over; the scalars after."""
        encoder = self.device.create_command_encoder()
        for _ in range(times):
            for entry in entries:
                self._pass(encoder, entry)
        self.device.queue.submit([encoder.finish()])
        return np.frombuffer(self.device.queue.read_buffer(self.buffers[6]),
                             dtype=np.float32)

    def solve(self, rhs: np.ndarray, tolerance: float, max_iterations: int,
              watch: Callable[[float], bool]
              ) -> tuple[np.ndarray | None, int]:
        """Solve A e = rhs from e = 0, until the residual falls by
        tolerance or after max_iterations. watch(relative residual)
        is called between chunks; False stops (e is then None). (e,
        iterations)."""
        self.device.queue.write_buffer(self.buffers[2], 0, rhs.ravel())
        start = float(self._run(('start', 'first'))[3])
        iterations = 0
        if start > 0:
            while iterations < max_iterations:
                k = min(CHUNK, max_iterations - iterations)
                rr = float(self._run(('apply', 'step', 'update', 'next',
                                      'direction'), k)[3])
                iterations += k
                if not np.isfinite(rr) or rr <= tolerance ** 2 * start:
                    break
                if not watch(np.sqrt(rr / start)):
                    return None, iterations
        e = np.frombuffer(self.device.queue.read_buffer(self.buffers[1]),
                          dtype=np.float32)
        return e, iterations


def _self_test(gpu: GpuSolver) -> None:
    """Solve a small foam on the GPU and on the CPU, and compare."""
    from scipy import ndimage

    f = ndimage.gaussian_filter(np.random.default_rng(5).random((14, 11, 9)),
                                1.2)
    phase = f > np.median(f)
    expected = diffuse(phase)['D']
    got = diffuse(phase, gpu=gpu)['D']
    # Both meet the flux tolerance; this catches a GPU that is wrong
    if not abs(got - expected) <= 1e-4 * expected:
        raise RuntimeError(f'the GPU gave D = {got}, not {expected}, in a '
                           'self-test')


def choose_solver(backend: str = 'auto') -> tuple['GpuSolver | None', str]:
    """(GPU solver or None for the CPU, description) for backend 'cpu',
    'gpu' or 'auto', as choose_backprojector does: 'gpu' raises
    RuntimeError if no GPU works, 'auto' then says why it uses the CPU."""
    if backend not in ('auto', 'cpu', 'gpu'):
        raise ValueError(f"Unknown backend {backend!r}; choose 'auto', "
                         "'cpu' or 'gpu'")
    if backend == 'cpu':
        return None, 'CPU'
    try:
        device = gpu_backprojector()
        # Kept with the device, so that it goes when forget_gpu() drops
        # the device; a failed self-test, too, is remembered until then.
        solver = getattr(device, 'diffusion_solver', None)
        if solver is None:
            try:
                solver = GpuSolver(device)
                _self_test(solver)
            except Exception as e:
                solver = str(e) or type(e).__name__
            device.diffusion_solver = solver
        if isinstance(solver, str):
            raise RuntimeError(solver)
        return solver, solver.description
    except RuntimeError as e:
        if backend == 'gpu':
            raise RuntimeError(f'No GPU available: {e}') from e
        return None, f'CPU ({e})'


class TortuosityFactor(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, threshold: float = 0.5,
                  phase: str = 'below', axis: str = 'x',
                  max_threads: int = 8, backend: str = 'auto'
                  ) -> dict | None:
        """Simulate diffusion through a phase, and give its tortuosity
        factor."""
        scalars = dataset.active_scalars
        if scalars is None:
            raise RuntimeError('No scalars found!')
        if phase not in ('above', 'below'):
            raise RuntimeError(f"Unknown phase {phase!r}; choose 'above' or "
                               "'below'")
        if axis not in AXES:
            raise RuntimeError(f"Unknown axis {axis!r}; choose 'x', 'y' or "
                               "'z'")
        spacing = dataset.spacing
        if spacing is not None and not np.allclose(spacing, spacing[0],
                                                   rtol=1e-3, atol=0):
            raise RuntimeError(
                'The tortuosity factor needs cubic voxels, but the voxel '
                f'size is {tuple(spacing)}; resample the volume first')
        self.progress.maximum = 100
        self.progress.value = 0
        self.progress.message = 'Simulating diffusion'
        # NaN is in neither phase
        mask = scalars < threshold if phase == 'below' else \
            scalars >= threshold

        def progress(fraction: float) -> None:
            self.progress.value = int(round(99 * fraction))

        threads = max(1, min(max_threads, os.cpu_count() or 1))
        try:
            gpu, where = choose_solver(backend)
        except ValueError as e:
            raise RuntimeError(str(e)) from e
        self.progress.message = f'Simulating diffusion on the {where}'

        def run(gpu: GpuSolver | None) -> dict | None:
            return diffuse(mask, AXES.index(axis), threads,
                           progress=progress,
                           should_stop=lambda: self.canceled, gpu=gpu)

        try:
            try:
                result = run(gpu)
            except NotConverged:
                raise
            except Exception as e:
                if gpu is None or backend == 'gpu':
                    raise
                # In 'auto', the CPU takes over
                if not isinstance(e, DoesNotFit):
                    forget_gpu()  # set it up again next time
                reason = str(e) or type(e).__name__
                self.progress.message = ('Simulating diffusion on the CPU '
                                         f'(the GPU could not: {reason})')
                result = run(None)
        except ValueError as e:
            raise RuntimeError(str(e)) from e
        if result is None:
            return None
        fraction = float(mask.sum()) / mask.size
        with np.errstate(divide='ignore'):
            # No path: no diffusion at all; no phase: nothing to say
            tau = (fraction / result['D'] if result['D'] > 0 else
                   np.inf if fraction > 0 else np.nan)
        table = np.array([[tau, result['D'], fraction,
                           result['percolating'] / mask.size,
                           result['iterations'], 100 * result['mismatch']]])

        child = dataset.create_child_dataset()
        child.set_scalars('Concentration', result['concentration'])
        child.active_name = 'Concentration'
        self.progress.value = 100
        return {
            'concentration': child,
            'tortuosity_factor': tomviz.utils.make_spreadsheet(COLUMNS,
                                                               table),
        }
