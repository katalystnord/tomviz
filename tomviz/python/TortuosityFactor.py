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
from typing import Callable
import os

import numpy as np

import tomviz.operators
import tomviz.utils
from tomviz.dataset import Dataset

# Face neighbours
FACES = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                  [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                  [[0, 0, 0], [0, 1, 0], [0, 0, 0]]], dtype=bool)
AXES = ('x', 'y', 'z')
# Converged when the residual is this small against the right-hand side,
# and the flux in and the flux out agree to this fraction
TOLERANCE = 1e-6
FLUX_TOLERANCE = 1e-3
COLUMNS = ['Tortuosity Factor', 'Relative Effective Diffusivity',
           'Volume Fraction', 'Percolating Volume Fraction', 'Iterations',
           'Flux Mismatch (%)']


class NotConverged(RuntimeError):
    pass


def through(phase: np.ndarray) -> np.ndarray:
    """The voxels of phase connected (through faces) to both the first
    and the last slice along axis 0."""
    from scipy import ndimage

    parts, _ = ndimage.label(phase, structure=FACES)
    ends = np.intersect1d(np.unique(parts[0]), np.unique(parts[-1]))
    return np.isin(parts, ends[ends > 0])


def diffuse(phase: np.ndarray, axis: int = 0, threads: int = 1,
            max_iterations: int | None = None,
            progress: Callable[[float], None] | None = None,
            should_stop: Callable[[], bool] | None = None
            ) -> dict | None:
    """Solve steady diffusion through a 3D mask phase along axis. A dict
    with the relative effective diffusivity 'D', the 'concentration'
    (float32, the shape of phase, 0 outside the connected phase), the
    'iterations', the flux 'mismatch' (fraction), and the 'percolating'
    voxel count. None if stopped; NotConverged if max_iterations
    (default 200 times the length plus 10000, more than any sample near
    percolation measured needed) are not enough."""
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
    # Bonds to the next voxel along each axis
    bonds = []
    for a in range(3):
        g = np.zeros(m.shape, dtype=bool)
        here = [slice(None)] * 3
        here[a] = slice(None, -1)
        there = [slice(None)] * 3
        there[a] = slice(1, None)
        g[tuple(here)] = m[tuple(here)] & m[tuple(there)]
        bonds.append(g)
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
    inverse = np.divide(1, diagonal, out=np.zeros(m.shape, np.float32),
                        where=diagonal > 0, dtype=np.float32)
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
    q = np.empty_like(x)
    # The preconditioned residual shares q's memory: in each slab, q is
    # used up before z is written there
    z = q
    d = np.empty_like(x)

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

        def start(a: int, b: int) -> None:
            apply(x, q, a, b)
            np.negative(q[a:b], out=r[a:b])
            if a == 0:
                r[0] += inlet
            np.multiply(inverse[a:b], r[a:b], out=z[a:b])
            d[a:b] = z[a:b]

        each(start)
        rz = dot(r, z)
        norm = np.sqrt(float((inlet.astype(np.float64) ** 2).sum()))
        first = None
        for iteration in range(max_iterations + 1):
            residual = np.sqrt(dot(r, r)) / norm
            if residual < TOLERANCE:
                flux_in, flux_out = fluxes()
                mismatch = abs(flux_in - flux_out) / (flux_in + flux_out) * 2
                if mismatch < FLUX_TOLERANCE:
                    break
            if iteration == max_iterations:
                raise NotConverged(
                    f'The diffusion did not converge in {max_iterations} '
                    f'iterations (residual {residual:.1e})')
            if iteration % 10 == 0:
                if should_stop is not None and should_stop():
                    return None
                if progress is not None and residual > 0:
                    first = first or residual
                    progress(min(1.0, max(0.0, np.log(first / residual) /
                                          np.log(first / TOLERANCE))))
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

    area = m.shape[1] * m.shape[2]
    result.update(D=(flux_in + flux_out) / 2 * n / area,
                  iterations=iteration, mismatch=mismatch)
    result['concentration'] = np.asfortranarray(
        np.moveaxis(x, 0, axis), dtype=np.float32)
    return result


class TortuosityFactor(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, threshold: float = 0.5,
                  phase: str = 'below', axis: str = 'x',
                  max_threads: int = 8) -> dict | None:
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
            result = diffuse(mask, AXES.index(axis), threads,
                             progress=progress,
                             should_stop=lambda: self.canceled)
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
