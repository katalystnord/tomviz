from concurrent.futures import ThreadPoolExecutor
import os
import threading

import numpy as np

import tomviz.operators
from tomviz.dataset import Dataset


def cpus() -> int:
    if hasattr(os, 'sched_getaffinity'):
        return max(1, len(os.sched_getaffinity(0)))
    return os.cpu_count() or 1


def known_frequencies(shape: tuple[int, int], theta: float, wedge: float,
                      kmin: float) -> np.ndarray:
    """The frequencies, as rfft2 has them, that are kept: all but those of
    stripes along theta, in degrees, within a wedge of so many degrees."""
    nx, ny = shape
    x = np.rint(np.fft.fftfreq(nx) * nx)[:, None]
    y = np.rint(np.fft.rfftfreq(ny) * ny)[None]
    # How far the direction of the frequency is from that of the wedge
    away = np.degrees(np.arctan2(x, y)) - (theta + 90)
    away = np.abs((away + 90) % 180 - 90)
    return (away > wedge / 2) | (x ** 2 + y ** 2 < kmin ** 2)


class Smoother:
    """Lowers the total variation of an image, in place. It works in strips
    that fit in the cache of a core, as many images are done at once.
    Smaller ones make the threads wait for each other."""

    ROWS = 200

    def __init__(self, shape: tuple[int, int]) -> None:
        nx, ny = shape
        # The image is 0 outside of its borders
        self.padded = np.zeros((nx + 2, ny + 2), np.float32)
        self.image = self.padded[1:-1, 1:-1]
        self.slope = np.empty(shape, np.float32)
        self.work = np.empty((3, self.ROWS + 1, ny + 1), np.float32)

    def slopes(self) -> float:
        """Sets slope to the direction in which the total variation grows and
        returns its length."""
        f, total = self.padded, 0.0
        for start in range(0, len(self.slope), self.ROWS):
            out = self.slope[start:start + self.ROWS]
            n = len(out) + 1
            down, right, length = self.work[:, :n]
            here = f[start:start + n, :-1]
            np.subtract(here, f[start + 1:start + n + 1, :-1], out=down)
            np.subtract(here, f[start:start + n, 1:], out=right)
            np.multiply(down, down, out=length)
            length += 1e-8
            length += right * right
            np.sqrt(length, out=length)
            down /= length
            right /= length
            np.add(down[1:, 1:], right[1:, 1:], out=out)
            out -= right[1:, :-1]
            out -= down[:-1, 1:]
            total += float(np.einsum('ij,ij->', out, out, dtype=np.float64))
        return max(float(np.sqrt(total)), 1e-30)

    def smooth(self, step: float, times: int) -> None:
        for _ in range(times):
            by = step / self.slopes()
            for start in range(0, len(self.slope), self.ROWS):
                rows = slice(start, start + self.ROWS)
                self.slope[rows] *= by
                self.image[rows] -= self.slope[rows]


class ArtifactsTVOperator(tomviz.operators.CancelableOperator):

    def clean(self, image: np.ndarray, known: np.ndarray, Niter: int,
              a: float, done: 'callable') -> np.ndarray | None:
        """One image without its stripes, None if canceled."""
        from scipy import fft
        image = image.astype(np.float32)
        data = fft.rfft2(image)[known]
        smoother = Smoother(image.shape)
        recon = smoother.image
        # Reconstruction starts as a random image.
        recon[:] = np.random.default_rng(0).random(image.shape, np.float32)
        for _ in range(Niter):
            if self.canceled:
                return None
            # Impose the data constraint, and that nothing is below 0.
            guess = fft.rfft2(recon)
            guess[known] = data
            constrained = np.maximum(fft.irfft2(guess, image.shape), 0)
            # Minimize the total variation, in steps by how much that changed.
            recon -= constrained
            change = float(np.sqrt(np.einsum('ij,ij->', recon, recon,
                                             dtype=np.float64)))
            recon[:] = constrained
            smoother.smooth(a * change, 20)
            done()
        return constrained

    def transform(self, dataset: Dataset, Niter: int = 100, a: float = 0.1,
                  wedgeSize: float = 5, kmin: float = 5,
                  theta: float = 0) -> None:
        """
        Remove Structured Artifacts with Total Variation Minimization"""

        array = dataset.active_scalars
        nz = array.shape[2]
        known = known_frequencies(array.shape[:2], theta, wedgeSize, kmin)
        out = np.empty_like(array, order='F')
        self.progress.maximum = nz * Niter
        lock = threading.Lock()
        finished = [0]

        def done() -> None:
            with lock:
                finished[0] += 1

        def one(i: int) -> None:
            image = self.clean(array[:, :, i], known, Niter, a, done)
            if image is None:
                return
            if np.issubdtype(array.dtype, np.integer):
                image = np.clip(np.rint(image), 0, np.iinfo(array.dtype).max)
            out[:, :, i] = image

        with ThreadPoolExecutor(min(nz, max(1, cpus() // 2))) as pool:
            jobs = [pool.submit(one, i) for i in range(nz)]
            for i, job in enumerate(jobs):
                while not job.done():
                    self.progress.value = finished[0]
                    self.progress.message = 'Processing Image No.%d/%d ' % (
                        finished[0] // Niter + 1, nz)
                    threading.Event().wait(0.2)
                job.result()
        if self.canceled:
            return
        dataset.active_scalars = out
